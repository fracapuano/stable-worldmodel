"""Population evaluation of multiple weight-bound Worlds with FastCEM."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from importlib.util import find_spec
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from typing_extensions import Self

from stable_worldmodel.evaluation import (
    EvaluationProtocol,
    EvaluationResults,
)
from stable_worldmodel.evaluation.records import episodes_from_rollout
from stable_worldmodel.planning import FastCEMSolver
from stable_worldmodel.policy import WorldModelPolicy
from stable_worldmodel.protocols import PopulationModel

from .envx import EnvXPool
from .world import World


def _same_device(actual: torch.device, expected: torch.device) -> bool:
    """Compare devices while allowing an implicit accelerator index."""
    return actual.type == expected.type and (
        expected.index is None or actual.index == expected.index
    )


def _equivalent(left: Any, right: Any) -> bool:
    """Structural equality for policy preprocessing configuration."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if torch.is_tensor(left):
        return torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, Mapping):
        return left.keys() == right.keys() and all(
            _equivalent(left[key], right[key]) for key in left
        )
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(
            _equivalent(a, b) for a, b in zip(left, right, strict=True)
        )
    if hasattr(left, '__dict__'):
        return _equivalent(vars(left), vars(right))
    try:
        result = left == right
        return (
            bool(result)
            if not isinstance(result, np.ndarray)
            else result.all()
        )
    except (TypeError, ValueError):
        return repr(left) == repr(right)


@dataclass(frozen=True)
class ManyWorldsTaskMetrics:
    """Device-resident outcomes in (population, tasks) order."""

    task_successes: torch.Tensor
    task_final_distances: torch.Tensor


@dataclass(frozen=True)
class ManyWorldsEvaluationResults:
    """Population planner tensors and ordinary per-World evaluation results.

    The leading dimension of planner tensors is the number of synchronized
    planning calls. The remaining leading dimensions are ``population`` and
    ``tasks``. Planner tensors, actions, and TwoRoom scores stay on the solver
    device.
    """

    model_names: tuple[str, ...]
    planned_actions: torch.Tensor
    planner_costs: torch.Tensor
    planner_variances: torch.Tensor
    environment_actions: torch.Tensor
    evaluations: tuple[EvaluationResults, ...]
    compiled: bool
    compile_error: str | None
    population_backend: str
    task_successes: torch.Tensor
    task_final_distances: torch.Tensor
    scores: torch.Tensor
    score_name: str

    @property
    def population_size(self) -> int:
        return len(self.model_names)

    @property
    def planning_calls(self) -> int:
        return self.planned_actions.size(0)

    @property
    def task_returns(self) -> np.ndarray:
        """Realized returns shaped ``(population, tasks)``."""
        return np.asarray(
            [
                [episode.episode_return for episode in result.episodes]
                for result in self.evaluations
            ],
            dtype=np.float64,
        )

    @property
    def fitness(self) -> np.ndarray:
        """TwoRoom score per population member, shaped ``(P,)``."""
        return self.scores.detach().cpu().numpy()

    @property
    def success_rates(self) -> np.ndarray:
        """Success percentage per population member, ``(P,)``."""
        return np.asarray(
            [result.success_rate for result in self.evaluations],
            dtype=np.float64,
        )


class ManyWorlds:
    """Evaluate weight-bound Worlds in one envX population run.

    Each input ``World`` must already have a ``WorldModelPolicy`` backed by a
    compatible ``FastCEMSolver``. This preserves the invariant that one World
    owns one concrete model instance and weight set. ``evaluate`` replaces the
    individual solver calls with one population FastCEM graph and executes the
    complete plans in one open-loop envX rollout. All population members and
    tasks execute together; device allocation failures propagate to the caller.

    Every LeWM parameter and persistent buffer may differ across Worlds. The
    model architecture, policy preprocessing, action space, and MPC
    configuration must remain identical so the population stays one tensor
    program.
    """

    def __init__(
        self,
        worlds: Sequence[World],
        *,
        model_names: Sequence[str] | None = None,
        population_size: int | None = None,
        task_pool: EvaluationProtocol | None = None,
    ) -> None:
        worlds = tuple(worlds)
        if not worlds:
            raise ValueError('ManyWorlds requires at least one World')
        if not all(isinstance(world, World) for world in worlds):
            raise TypeError('worlds must contain only World instances')
        if len({id(world) for world in worlds}) != len(worlds):
            raise ValueError('worlds must contain distinct World instances')
        if population_size is not None:
            if len(worlds) != 1:
                raise ValueError(
                    'population-forward evaluation requires exactly one World'
                )
            if population_size < 1:
                raise ValueError('population_size must be positive')

        self.worlds = worlds
        self._population_size = (
            len(worlds) if population_size is None else int(population_size)
        )
        self._uses_population_model = population_size is not None
        self.policies = tuple(self._policy_for(world) for world in worlds)
        self.models = tuple(
            self._model_for(policy) for policy in self.policies
        )
        for model in self.models:
            model.eval()
        self._validate_world_shapes()
        self._validate_envx_worlds()
        self._envx_episode_limit = self._common_episode_limit()
        if find_spec('envx') is None:
            raise ImportError(
                'ManyWorlds requires envX. Install the pinned envX revision '
                'documented in docs/api/world.md.'
            )
        self.envs = self.worlds[0].envs
        self._member_envs = None
        self._closed = False
        self._bootstrap_simulator_count = self.num_tasks
        # A fixed pool bounds the cache and keeps its ownership with evaluation.
        # Preprocessing must remain fixed for the lifetime of this instance.
        self._task_pool = task_pool
        self._task_cache = None
        self._task_indices = {}
        if task_pool is not None:
            if task_pool.environment != self.worlds[0].env_name:
                raise ValueError('task pool environment differs from World')
            self._task_indices = {
                replace(task, _legacy_key=None).key: index
                for index, task in enumerate(task_pool.tasks)
            }
            if len(self._task_indices) != len(task_pool.tasks):
                raise ValueError(
                    'task pool contains duplicate task identities'
                )

        if model_names is None:
            model_names = (
                tuple(
                    f'candidate-{index}'
                    for index in range(self.population_size)
                )
                if self._uses_population_model
                else tuple(
                    str(getattr(world, 'name', f'world-{index}'))
                    for index, world in enumerate(worlds)
                )
            )
        else:
            model_names = tuple(str(name) for name in model_names)
        if len(model_names) != self.population_size:
            raise ValueError(
                'model_names must contain one name per population member'
            )
        if len(set(model_names)) != len(model_names):
            raise ValueError('model_names must be unique')
        self.model_names = tuple(model_names)

    @classmethod
    def init(
        cls,
        *,
        worlds: Sequence[World],
        model_names: Sequence[str] | None = None,
    ) -> Self:
        """Named constructor matching ``ManyWorlds.init(worlds=[...])``."""
        return cls(worlds=worlds, model_names=model_names)

    @classmethod
    def from_population(
        cls,
        world: World,
        *,
        population_size: int,
        model_names: Sequence[str] | None = None,
        task_pool: EvaluationProtocol | None = None,
    ) -> Self:
        """Evaluate a population, optionally reusing a fixed pool's task inputs.

        With task_pool, reset/render/preprocessing run once for that pool.
        Model-dependent embeddings, plans and outcomes are always recomputed.
        Recreate ManyWorlds if task preparation or preprocessing changes.
        """
        return cls(
            worlds=(world,),
            model_names=model_names,
            population_size=population_size,
            task_pool=task_pool,
        )

    def _common_episode_limit(self) -> int:
        limits = {world.envs.max_episode_steps for world in self.worlds}
        if len(limits) != 1:
            raise ValueError(
                'envX requires the same positive max_episode_steps'
            )
        limit = int(limits.pop())
        if limit < 1:
            raise ValueError(
                'envX requires every World task to use the same positive '
                'max_episode_steps'
            )
        return limit

    @staticmethod
    def _policy_for(world: World) -> WorldModelPolicy:
        policy = world.policy
        if not isinstance(policy, WorldModelPolicy):
            raise TypeError(
                'each World must have an attached WorldModelPolicy before it '
                'is passed to ManyWorlds'
            )
        if not isinstance(policy.solver, FastCEMSolver):
            raise TypeError(
                'each World policy must use FastCEMSolver so its model and '
                'planning configuration are explicit'
            )
        return policy

    @staticmethod
    def _model_for(policy: WorldModelPolicy) -> nn.Module:
        model = getattr(policy.solver.cost, 'model', None)
        if not isinstance(model, nn.Module):
            raise TypeError(
                'each FastCEM cost must expose its world model as cost.model'
            )
        return model

    def _validate_envx_worlds(self) -> None:
        """Reject every simulator configuration outside the tested envX path."""
        if any(world.execution_backend != 'envx' for world in self.worlds):
            raise ValueError('ManyWorlds requires envX World execution')
        if len({world.env_name for world in self.worlds}) != 1:
            raise ValueError('ManyWorlds cannot mix environments')
        first = self.worlds[0]

        for world in self.worlds:
            if (
                world.env_name != first.env_name
                or world.envs.device != first.envs.device
                or world.envs.image_shape != first.envs.image_shape
                or not _equivalent(
                    world.envs.envx_options, first.envs.envx_options
                )
                or not _equivalent(
                    world.envs.image_transform, first.envs.image_transform
                )
                or not _equivalent(
                    world.envs.goal_transform, first.envs.goal_transform
                )
            ):
                raise ValueError(
                    'envX Worlds must share environment, device, rendering and simulator options'
                )

    @property
    def population_size(self) -> int:
        return self._population_size

    @property
    def num_tasks(self) -> int:
        return self.worlds[0].num_envs

    @property
    def simulator_count(self) -> int:
        """Number of independently simulated population/task states."""
        return self.population_size * self.num_tasks

    @property
    def bootstrap_simulator_count(self) -> int:
        """Task states used to render initial/goal observations."""
        return self._bootstrap_simulator_count

    @property
    def config(self):
        return self.policies[0].cfg

    def close(self) -> None:
        """Close every owned World; safe when the Worlds are already closed."""
        if self._member_envs is not None:
            self._member_envs.close()
            self._member_envs = None
        for world in self.worlds:
            world.close()
        self._task_cache = None
        self._closed = True

    def _validate_world_shapes(self) -> None:
        first_world = self.worlds[0]
        first_policy = self.policies[0]
        first_model = self.models[0]
        first_solver = first_policy.solver
        first_space = first_world.envs.single_action_space
        if not isinstance(first_space, gym.spaces.Box):
            raise TypeError(
                'population FastCEM requires a continuous Box action space'
            )

        for index, (world, policy, model) in enumerate(
            zip(
                self.worlds[1:],
                self.policies[1:],
                self.models[1:],
                strict=True,
            ),
            start=1,
        ):
            if world.num_envs != first_world.num_envs:
                raise ValueError(
                    f'World {index} has {world.num_envs} envs; expected '
                    f'{first_world.num_envs}'
                )
            if policy.cfg != first_policy.cfg:
                raise ValueError('all Worlds must use the same PlanConfig')
            if policy.history_keys != first_policy.history_keys:
                raise ValueError('all Worlds must use the same history_keys')
            if not _equivalent(policy.process, first_policy.process):
                raise ValueError('all Worlds must use identical preprocessing')
            if not _equivalent(policy.transform, first_policy.transform):
                raise ValueError('all Worlds must use identical transforms')
            space = world.envs.single_action_space
            if (
                type(space) is not type(first_space)
                or space.shape != first_space.shape
                or not np.array_equal(space.low, first_space.low)
                or not np.array_equal(space.high, first_space.high)
            ):
                raise ValueError('all Worlds must use the same action space')
            if type(model) is not type(first_model):
                raise TypeError(
                    'all world models must have the same concrete type'
                )
            for attribute in (
                'batch_size',
                'num_samples',
                'var_scale',
                'n_steps',
                'topk',
                'device',
                'dtype',
            ):
                if getattr(policy.solver, attribute) != getattr(
                    first_solver, attribute
                ):
                    raise ValueError(
                        f'all Worlds must use the same FastCEM {attribute}'
                    )

    def _validate_population(
        self,
        solver: FastCEMSolver,
        population: PopulationModel | None,
    ) -> None:
        if not isinstance(solver, FastCEMSolver):
            raise TypeError('solver must be a FastCEMSolver')
        if getattr(solver._tensor_cost, 'model', None) is not self.models[0]:
            raise ValueError("solver must use the first World's FastCEM model")
        if population is not None:
            if population.population_size != self.population_size:
                raise ValueError(
                    'population model size does not match ManyWorlds'
                )
            if population.model is not self.models[0]:
                raise ValueError(
                    'population model must wrap the World policy model'
                )
            return

        base_state = self.models[0].state_dict()
        expected_device = torch.device(solver.device)
        for index, model in enumerate(self.models):
            state = model.state_dict()
            if state.keys() != base_state.keys():
                raise ValueError(
                    f'model {index} has a different state-dict schema'
                )
            for name, reference in base_state.items():
                value = state[name]
                if value.shape != reference.shape:
                    raise ValueError(
                        f'model {index} state tensor {name!r} has shape '
                        f'{tuple(value.shape)}, expected {tuple(reference.shape)}'
                    )
                if value.dtype != reference.dtype or not _same_device(
                    value.device, expected_device
                ):
                    raise ValueError(
                        f'model {index} state tensor {name!r} must use '
                        f'{expected_device}/{reference.dtype}'
                    )

    def _infer_eval_budget(self) -> int:
        return self._envx_episode_limit

    def _environment_plan_tensor(
        self, planned: torch.Tensor, eval_budget: int
    ) -> torch.Tensor:
        """Expand a complete blocked plan on-device for an envX rollout."""
        population, tasks = planned.shape[:2]
        raw_shape = self.worlds[0].envs.single_action_space.shape
        raw_dim = int(np.prod(raw_shape))
        actions = planned.reshape(
            population,
            tasks,
            self.config.plan_len,
            raw_dim,
        )[:, :, :eval_budget]
        actions = actions.detach().float()
        if isinstance(self.worlds[0].envs, EnvXPool):
            return self.policies[0]._decode_actions(actions)
        process = self.policies[0].process
        if 'action' in process:
            transformed = process['action'].inverse_transform(
                actions.reshape(-1, raw_dim)
            )
            if not torch.is_tensor(transformed):
                raise TypeError(
                    'ManyWorlds action inverse_transform must return a '
                    'torch.Tensor so the envX hot path remains device-resident'
                )
            if transformed.device != actions.device:
                raise ValueError(
                    'ManyWorlds action inverse_transform must preserve the '
                    f'input device {actions.device}, got {transformed.device}'
                )
            actions = transformed.reshape(
                population, tasks, eval_budget, raw_dim
            )
        return actions.reshape(population, tasks, eval_budget, *raw_shape)

    def _notify_plans(
        self,
        info: dict[str, Any],
        output: dict[str, Any],
        *,
        selected_horizon: int,
        shared_info: bool,
    ) -> None:
        """Preserve each policy's ordinary post-plan observer contract."""
        if shared_info:
            policy = self.policies[0]
            if policy.on_plan is not None:
                policy.on_plan(
                    {
                        'env_indices': tuple(range(self.num_tasks)),
                        'controller_input': info,
                        'solver_output': output,
                        'selected_plan': output['actions'][
                            :, :, :selected_horizon
                        ],
                    }
                )
            return
        for world_index, policy in enumerate(self.policies):
            controller_input = {
                key: value[world_index] for key, value in info.items()
            }
            actions = output['actions'][world_index]
            solver_output = {
                'actions': actions,
                'costs': output['costs'][world_index],
                'mean': [output['mean'][0][world_index]],
                'var': [output['var'][0][world_index]],
                'compiled': output['compiled'],
                'compile_error': output['compile_error'],
                'population_backend': output['population_backend'],
                'solve_time_seconds': output['solve_time_seconds'],
            }
            event = {
                'env_indices': tuple(range(self.num_tasks)),
                'controller_input': controller_input,
                'solver_output': solver_output,
                'selected_plan': actions[:, :selected_horizon],
            }
            if policy.on_plan is not None:
                policy.on_plan(event)

    def _reset_envx(
        self,
        protocol: EvaluationProtocol,
        eval_budget: int,
        *,
        expand_population: bool,
    ) -> dict[str, Any]:
        """Restore/render only T task states before population planning."""
        self._bootstrap_simulator_count = self.num_tasks
        first = self.worlds[0]
        first._reset_from_protocol(protocol, eval_budget)
        for world in self.worlds[1:]:
            if world.env_name != protocol.environment or world.num_envs != len(
                protocol.tasks
            ):
                raise ValueError(
                    'protocol environment or task count differs from World'
                )
        for policy in self.policies[1:]:
            policy.reset_state()

        # Pixel preprocessing is performed for T initial/goal frames, not P*T.
        task_info = self.policies[0]._prepare_info(first.infos)
        if not expand_population:
            return task_info
        population_info = {}
        for key, value in task_info.items():
            if torch.is_tensor(value) and value.size(0) == self.num_tasks:
                population_info[key] = value.unsqueeze(0).expand(
                    self.population_size, *value.shape
                )
            elif (
                isinstance(value, np.ndarray)
                and value.shape[0] == self.num_tasks
            ):
                population_info[key] = np.broadcast_to(
                    value[None], (self.population_size, *value.shape)
                )
        return population_info

    @staticmethod
    def _score_two_rooms(
        protocol: EvaluationProtocol,
        successes: torch.Tensor,
        distances: torch.Tensor,
    ) -> tuple[str, torch.Tensor]:
        """Aggregate per-task TwoRoom outcomes on the solver device."""
        score_name = str(dict(protocol.metadata).get('score', 'distance'))
        if score_name == 'success':
            return score_name, successes.float().mean(dim=1)
        if score_name == 'distance':
            image_diagonal = float(np.hypot(224, 224))
            return score_name, 1.0 - distances.float().mean(
                dim=1
            ) / image_diagonal
        raise ValueError(
            "TwoRoom protocol metadata score must be 'distance' or 'success', "
            f'got {score_name!r}'
        )

    def _reset_member_protocols(self, protocols):
        """Return observations and rollout state for all P*T tasks.

        The native pool retains its reset inputs for the ensuing rollout.
        """
        self._bootstrap_simulator_count = self.simulator_count
        if self._member_envs is None:
            self._member_envs = self.envs._with_num_envs(
                self.population_size * self.num_tasks
            )
        tasks = tuple(
            task for protocol in protocols for task in protocol.tasks
        )
        _, raw_info = self._member_envs.reset(
            seed=[task.environment_seed for task in tasks],
            options=[World._task_reset_options(task) for task in tasks],
        )
        raw_info['controller_seed'] = np.asarray(
            [task.controller_seed for task in tasks], dtype=np.int64
        )[:, None]
        for policy in self.policies:
            policy.reset_state()
        info = self.policies[0]._prepare_info(raw_info)
        info = {
            key: value.reshape(
                self.population_size, self.num_tasks, *value.shape[1:]
            )
            for key, value in info.items()
            if isinstance(value, (torch.Tensor, np.ndarray))
        }
        return info, None

    def _reset_cached_protocols(self, protocols):
        """Select matching observations and starting inputs from the fixed pool."""
        if any(
            protocol.environment != self._task_pool.environment
            or len(protocol.tasks) != self.num_tasks
            for protocol in protocols
        ):
            raise ValueError(
                'protocols must match the World environment and task count'
            )
        tasks = tuple(
            task for protocol in protocols for task in protocol.tasks
        )
        try:
            indices = np.asarray(
                [
                    self._task_indices[replace(task, _legacy_key=None).key]
                    for task in tasks
                ],
                dtype=np.int64,
            ).reshape(self.population_size, self.num_tasks)
        except KeyError as error:
            raise ValueError(
                'assigned task differs from the fixed task pool'
            ) from error

        self._bootstrap_simulator_count = 0
        if self._task_cache is None:
            pool = self.envs._with_num_envs(len(self._task_pool.tasks))
            try:
                _, raw = pool.reset(
                    seed=[
                        task.environment_seed for task in self._task_pool.tasks
                    ],
                    options=[
                        World._task_reset_options(task)
                        for task in self._task_pool.tasks
                    ],
                )
                prepared = self.policies[0]._prepare_info(raw)
                info = {}
                for key, value in prepared.items():
                    if key == 'controller_seed':
                        continue
                    if key == 'render_time':
                        value = torch.zeros_like(value)
                    if torch.is_tensor(value):
                        info[key] = value.to(self.envs.device).clone()
                    elif isinstance(value, np.ndarray):
                        info[key] = value.copy()
                self._task_cache = (info, pool.snapshot())
                self._bootstrap_simulator_count = len(self._task_pool.tasks)
            finally:
                pool.close()

        import jax

        cached_info, cached_state = self._task_cache
        shared = bool(np.all(indices == indices[:1]))
        observation_indices = indices[0] if shared else indices.reshape(-1)
        torch_indices = torch.as_tensor(
            observation_indices, device=self.envs.device
        )
        info = {}
        for key, value in cached_info.items():
            selected = (
                value.index_select(0, torch_indices)
                if torch.is_tensor(value)
                else value[observation_indices].copy()
            )
            if shared:
                shape = (self.population_size, *selected.shape)
                selected = (
                    selected.unsqueeze(0).expand(shape)
                    if torch.is_tensor(selected)
                    else np.broadcast_to(selected, shape)
                )
            else:
                selected = selected.reshape(
                    self.population_size, self.num_tasks, *selected.shape[1:]
                )
            info[key] = selected
        info['controller_seed'] = np.asarray(
            [task.controller_seed for task in tasks], dtype=np.int64
        ).reshape(self.population_size, self.num_tasks, 1)
        jax_indices = jax.device_put(indices.reshape(-1), self.envs.jax_device)
        initial_state = jax.tree.map(
            lambda value: value[jax_indices], cached_state
        )
        if self._member_envs is None:
            self._member_envs = self.envs._with_num_envs(self.simulator_count)
        for policy in self.policies:
            policy.reset_state()
        return info, initial_state

    def _rollout_member_plans(self, initial_state, actions):
        """Execute plans with the state returned by _reset_member_protocols."""
        if initial_state is None:
            return self._member_envs.rollout(actions)
        return self._member_envs.rollout(actions, initial_state=initial_state)

    @torch.inference_mode()
    def _evaluate_envx(
        self,
        protocol: EvaluationProtocol | Sequence[EvaluationProtocol],
        *,
        solver: FastCEMSolver,
        population: PopulationModel | None,
        eval_budget: int,
        record: bool,
        tensors_only: bool = False,
    ) -> ManyWorldsEvaluationResults | ManyWorldsTaskMetrics:
        """Plan once and score every full plan in one compiled envX rollout."""
        if record:
            raise ValueError(
                'envX ManyWorlds rollouts do not materialize per-step records'
            )
        if eval_budget > self.config.plan_len:
            raise ValueError(
                f'eval_budget {eval_budget} exceeds the generated plan length '
                f'{self.config.plan_len}'
            )

        initial_state = None
        member_tasks = not isinstance(protocol, EvaluationProtocol)
        protocols = (
            tuple(protocol)
            if member_tasks
            else (protocol,) * self.population_size
        )
        if self._task_pool is not None:
            info, initial_state = self._reset_cached_protocols(protocols)
            member_tasks = True
        elif member_tasks:
            info, initial_state = self._reset_member_protocols(protocols)
        else:
            info = self._reset_envx(
                protocol, eval_budget, expand_population=population is None
            )
        seeds = info.get('controller_seed')
        noise_tasks = (
            self.population_size * self.num_tasks
            if member_tasks
            else self.num_tasks
        )
        if seeds is not None:
            if member_tasks:
                seeds = seeds.reshape(noise_tasks, 1)
            elif population is None:
                seeds = seeds[0]
        noise = solver._batch_noise(
            noise_tasks,
            0,
            seeds,
            np.zeros((noise_tasks, 1), dtype=np.int64),
        )
        solver_options = {}
        if member_tasks:
            noise = noise.reshape(
                solver.n_steps,
                self.population_size,
                self.num_tasks,
                *noise.shape[2:],
            ).movedim(1, 0)
            solver_options['population_in_dims'] = 0
        output = solver.solve_population(
            info,
            self.models if population is None else population,
            noise=noise,
            **solver_options,
        )
        planned = output['actions']
        self._notify_plans(
            info,
            output,
            selected_horizon=self.config.horizon,
            shared_info=population is not None,
        )
        actions = self._environment_plan_tensor(planned, eval_budget)

        if member_tasks:
            flat = actions.reshape(
                1, self.population_size * self.num_tasks, *actions.shape[2:]
            )
            flat_outcome = self._rollout_member_plans(initial_state, flat)
            outcome = type(flat_outcome)(
                **{
                    field.name: getattr(flat_outcome, field.name).reshape(
                        self.population_size,
                        self.num_tasks,
                        *getattr(flat_outcome, field.name).shape[2:],
                    )
                    for field in fields(flat_outcome)
                }
            )
        else:
            outcome = self.worlds[0].envs.rollout(actions)
        first_protocol = protocols[0]
        if self.worlds[0].env_name != 'swm/TwoRoom-v1':
            score_name = str(
                dict(first_protocol.metadata).get('score', 'distance')
            )
            if score_name == 'distance':
                scores = -outcome.final_distances.float().mean(dim=1)
            elif score_name == 'success':
                scores = outcome.successes.float().mean(dim=1)
            else:
                raise ValueError(
                    "protocol score must be 'distance' or 'success'"
                )
        else:
            score_name, scores = self._score_two_rooms(
                first_protocol, outcome.successes, outcome.final_distances
            )
        if tensors_only:
            return ManyWorldsTaskMetrics(
                task_successes=outcome.successes,
                task_final_distances=outcome.final_distances,
            )

        episodes = episodes_from_rollout(protocol, outcome)
        distance_values = outcome.final_distances.detach().cpu().numpy()

        evaluations = tuple(
            EvaluationResults(
                backend=self.model_names[population_index],
                backend_type=(
                    f'{type(self.models[0 if population is not None else population_index]).__module__}.'
                    f'{type(self.models[0 if population is not None else population_index]).__qualname__}'
                ),
                protocol_digest=member_protocol.digest,
                episodes=episodes[population_index],
                model_queries=(),
                metadata={
                    'split': member_protocol.split,
                    'environment': member_protocol.environment,
                    'eval_budget': eval_budget,
                    'population_index': population_index,
                    'simulator_backend': 'envx',
                    'mean_final_distance': float(
                        distance_values[population_index].mean()
                    ),
                },
            )
            for population_index, member_protocol in enumerate(protocols)
        )
        return ManyWorldsEvaluationResults(
            model_names=self.model_names,
            planned_actions=planned.unsqueeze(0),
            planner_costs=output['costs'].unsqueeze(0),
            planner_variances=output['var'][0].unsqueeze(0),
            environment_actions=actions,
            evaluations=evaluations,
            compiled=bool(output['compiled']),
            compile_error=output['compile_error'],
            population_backend=output['population_backend'] or 'unknown',
            task_successes=outcome.successes,
            task_final_distances=outcome.final_distances,
            scores=scores,
            score_name=score_name,
        )

    @torch.inference_mode()
    def evaluate(
        self,
        protocol: EvaluationProtocol | Sequence[EvaluationProtocol],
        *,
        solver: FastCEMSolver,
        population: PopulationModel | None = None,
        eval_budget: int | None = None,
        record: bool = False,
        tensors_only: bool = False,
    ) -> ManyWorldsEvaluationResults | ManyWorldsTaskMetrics:
        """Evaluate all Worlds with population-batched FastCEM.

        There is no per-World solver call or model loop: CEM, model ranking,
        action postprocessing, and environment execution stay tensorized across
        the population on the accelerator. Pass one protocol to share its
        tasks, or P protocols to assign one fixed-size task minibatch per
        member. Results retain the input member/task ordering. Call ``close``
        to release the additional task pool used by per-member protocols.
        When constructed with task_pool, task inputs are prepared once and
        selected internally; evaluate receives only the assigned protocols.

        Set ``tensors_only=True`` when training needs just task successes and
        final distances. This skips host transfers for episode reporting and
        the construction of per-member evaluation records.
        """
        if self._closed or any(world._closed for world in self.worlds):
            raise RuntimeError('ManyWorlds or its input World is closed')
        if not isinstance(protocol, EvaluationProtocol):
            if not isinstance(protocol, Sequence) or not all(
                isinstance(item, EvaluationProtocol) for item in protocol
            ):
                raise TypeError(
                    'protocol must be an EvaluationProtocol or a sequence of protocols'
                )
            protocol = tuple(protocol)
            if len(protocol) != self.population_size:
                raise ValueError('expected one protocol per population member')
            if any(
                item.environment != self.worlds[0].env_name
                or len(item.tasks) != self.num_tasks
                for item in protocol
            ):
                raise ValueError(
                    'member protocols must match the World environment and task count'
                )
            score = str(dict(protocol[0].metadata).get('score', 'distance'))
            if any(
                str(dict(item.metadata).get('score', 'distance')) != score
                for item in protocol
            ):
                raise ValueError('member protocols must use the same score')
        if eval_budget is None:
            eval_budget = self._infer_eval_budget()
        if eval_budget < 1:
            raise ValueError('eval_budget must be positive')
        if self._uses_population_model != (population is not None):
            raise ValueError(
                'population-forward ManyWorlds evaluation requires a '
                'population model'
            )

        solver.configure(
            action_space=self.worlds[0].envs.action_space,
            n_envs=self.num_tasks,
            config=self.config,
        )
        self._validate_population(solver, population)
        return self._evaluate_envx(
            protocol,
            solver=solver,
            population=population,
            eval_budget=eval_budget,
            record=record,
            tensors_only=tensors_only,
        )


__all__ = [
    'ManyWorlds',
    'ManyWorldsEvaluationResults',
    'ManyWorldsTaskMetrics',
]
