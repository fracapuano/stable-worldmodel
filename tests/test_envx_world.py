"""Frozen-task contracts and the public World/ManyWorlds envX boundary."""

from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

import stable_worldmodel as swm
from stable_worldmodel.evaluation import EvaluationProtocol, EvaluationTask
from stable_worldmodel.planning import (
    FastCEMSolver,
    GoalMSE,
    ShootingCostEvaluator,
)
from stable_worldmodel.world.envx import (
    ENVIRONMENTS,
    EnvXPool,
    _Engine,
    task_inputs,
)

HAS_ENVX = find_spec('envx') is not None
DEVICE = os.environ.get('SWM_ENVX_TEST_DEVICE', 'cpu')
integration = pytest.mark.skipif(
    not HAS_ENVX, reason='optional envX dependency'
)


def protocol(name='pusht', count=2):
    if name == 'cube':
        return EvaluationProtocol.read(
            Path(__file__).parent / 'data/envx_tasks/cube.json'
        )
    tasks = []
    for i in range(count):
        if name == 'pusht':
            start = (100.0 + i * 20, 100, 250, 250, 0, 0, 0)
            goal = (160.0 + i * 20, 100, 250, 250, 0, 0, 0)
            options = (('goal_state', goal), ('variation', []))
        elif name == 'two-room':
            start, goal = (40.0 + i * 140, 49.0), (180.0 - i * 140, 49.0)
            options = (('variation', []),)
        else:
            start, goal = (0.2 + i * 0.1, -0.3), (0.6, -0.7)
            options = (
                (
                    'reacher_task',
                    {
                        'start_qpos': start,
                        'start_qvel': [0.3, -0.2],
                        'goal_qpos': goal,
                        'goal_qvel': [-0.1, 0.1],
                    },
                ),
            )
        tasks.append(
            EvaluationTask(i, i + 11, i, start, goal, i, options=options)
        )
    environment = (
        'swm/TwoRoom-v1'
        if name == 'two-room'
        else next(k for k, v in ENVIRONMENTS.items() if v == name)
    )
    return EvaluationProtocol('test', environment, tuple(tasks))


def world_for(protocol, *, pixels=False, cap=7, **kwargs):
    return swm.World(
        protocol.environment,
        len(protocol.tasks),
        image_shape=(16, 16) if pixels else None,
        add_pixels=pixels,
        device=DEVICE,
        max_episode_steps=cap,
        **kwargs,
    )


def test_contract_uses_existing_full_reacher_state_without_mutation():
    task = protocol('reacher').tasks[0]
    options = swm.World._task_reset_options(task)
    original = deepcopy(options)
    start, goal, contract = task_inputs('reacher', options)
    np.testing.assert_array_equal(
        start['qvel'], np.asarray([0.3, -0.2], np.float32)
    )
    np.testing.assert_array_equal(
        goal['qpos'], np.asarray(task.goal, np.float32)
    )
    assert contract['repeat'] == 2
    assert options['reacher_task'] == original['reacher_task']
    options['reacher_task']['start_qpos'] = [1, 2]
    with pytest.raises(ValueError, match='disagrees'):
        task_inputs('reacher', options)


def test_missing_full_state_is_an_error_instead_of_random_reset():
    with pytest.raises(ValueError, match='qvel'):
        task_inputs('reacher', {'state': [0, 0], 'target_state': [1, 1]})
    with pytest.raises(ValueError, match='qpos'):
        task_inputs('cube', {'state': [0, 0, 0], 'target_state': [1, 1, 1]})


def _metric_engine(name):
    if name == 'pusht':
        pytest.importorskip('envx')
    engine = _Engine.__new__(_Engine)
    engine.name = name
    engine.adapter = SimpleNamespace(vector=lambda value: value)
    return engine


# RMS radius of the eight T vertices about the body origin, in pixels.
_T_VERTEX_RMS_RADIUS = np.sqrt(5962.5)


@integration
def test_contract_metrics_and_wrapped_angle():
    import jax.numpy as jnp

    for name, states, goals, expected in (
        (
            'cube',
            [[0, 0, 0], [0.041, 0, 0]],
            [[0.04, 0, 0], [0, 0, 0]],
            [True, False],
        ),
        ('reacher', [[0, 0], [0.051, 0]], [[0.049, 0], [0, 0]], [True, False]),
        (
            'pusht',
            [[0, 0, 0, 0, 0.01, 10, 0], [20, 0, 0, 0, 0, 0, 0]],
            [[0, 0, 0, 0, 2 * np.pi - 0.01, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
            [True, False],
        ),
    ):
        engine = _metric_engine(name)
        _, distances, success = engine._metrics(
            jnp.asarray(states),
            jnp.asarray(goals),
            {
                'threshold': 0.04 if name == 'cube' else 0.05,
                'position_threshold': 20,
                'angle_threshold': np.pi / 9,
            },
        )
        np.testing.assert_array_equal(success, expected)
        if name == 'pusht':
            # Goal distance stays positive inside success; the boundary stays strict.
            np.testing.assert_allclose(
                distances,
                [2 * _T_VERTEX_RMS_RADIUS * np.sin(0.01), 20],
                atol=1e-4,
            )


@pytest.mark.parametrize(
    'position,angle,goal_angle,expected,expected_success',
    [
        ([0, 0], 0, 0, 0, True),
        ([3, 4], 0, 0, 5, True),
        ([20, 0], 0, 0, 20, False),
        ([0, 0], np.pi / 2, 0, np.sqrt(2) * _T_VERTEX_RMS_RADIUS, False),
        (
            [0, 0],
            np.deg2rad(359),
            np.deg2rad(1),
            2 * _T_VERTEX_RMS_RADIUS * np.sin(np.deg2rad(1)),
            True,
        ),
        (
            [0, 0],
            np.deg2rad(1),
            np.deg2rad(359),
            2 * _T_VERTEX_RMS_RADIUS * np.sin(np.deg2rad(1)),
            True,
        ),
        ([0, 0], np.pi, 0, 2 * _T_VERTEX_RMS_RADIUS, False),
    ],
)
def test_pusht_vertex_rms_distance_ignores_velocity(
    position, angle, goal_angle, expected, expected_success
):
    jax = pytest.importorskip('jax')
    jnp = pytest.importorskip('jax.numpy')
    engine = _metric_engine('pusht')
    states = jnp.asarray(
        [
            [0, 0, *position, angle, 300, -400],
            [0, 0, *position, angle, 0, 0],
        ]
    )
    goals = jnp.asarray([[0, 0, 0, 0, goal_angle, 0, 0]] * 2)
    options = swm.World._task_reset_options(protocol().tasks[0])
    _, _, contract = task_inputs('pusht', options)
    _, distance, success = jax.jit(engine._metrics)(states, goals, contract)
    np.testing.assert_allclose(
        distance, [expected, expected], rtol=1e-5, atol=1e-4
    )
    np.testing.assert_array_equal(
        success, [expected_success, expected_success]
    )


def test_pusht_fitness_distance_preserves_native_success():
    jax = pytest.importorskip('jax')
    jnp = pytest.importorskip('jax.numpy')
    native = pytest.importorskip('stable_worldmodel.envs.pusht.env').PushT()
    engine = _metric_engine('pusht')
    states = np.asarray(
        [
            [100, 200, 3, 4, np.pi / 6, 300, -400],
            [0, 0, 0, 0, np.deg2rad(359), 0, 0],
        ],
        dtype=np.float32,
    )
    goals = np.asarray(
        [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, np.deg2rad(1), 0, 0]],
        dtype=np.float32,
    )
    options = swm.World._task_reset_options(protocol().tasks[0])
    _, _, contract = task_inputs('pusht', options)
    try:
        native.variation_space.set_value(
            {'block.shape': native.shapes.index('T')}
        )
        expected_success, native_distance = zip(
            *(
                native.eval_state(goal, state)
                for goal, state in zip(goals, states, strict=True)
            ),
            strict=True,
        )
        _, distances, success = jax.jit(engine._metrics)(
            jnp.asarray(states), jnp.asarray(goals), contract
        )
        np.testing.assert_allclose(
            distances,
            [
                np.hypot(100, 200),
                2 * _T_VERTEX_RMS_RADIUS * np.sin(np.deg2rad(1)),
            ],
            rtol=1e-5,
            atol=1e-4,
        )
        # Native environment rewards retain their original distance definition.
        np.testing.assert_allclose(
            native_distance, [np.sqrt(50925), 2], rtol=1e-5
        )
        np.testing.assert_array_equal(success, expected_success)
    finally:
        native.close()


def test_pusht_distance_uses_larger_t_or_pusher_displacement():
    jax = pytest.importorskip('jax')
    jnp = pytest.importorskip('jax.numpy')
    states = jnp.asarray(
        [
            [10, 0, 5, 0, 0, 0, 0],
            [2, 0, 5, 0, 0, 0, 0],
            [100, 0, 50, 0, 0, 0, 0],
            [25, 0, 50, 0, 0, 0, 0],
            [19, 0, 0, 0, 0, 0, 0],
            [10, 0, 19, 0, 0, 0, 0],
            [15, 0, 15, 0, 0, 0, 0],
        ],
        dtype=jnp.float32,
    )
    contract = {'position_threshold': 20, 'angle_threshold': np.pi / 9}
    _, distances, success = jax.jit(_metric_engine('pusht')._metrics)(
        states, jnp.zeros_like(states), contract
    )
    np.testing.assert_allclose(
        distances, [10, 5, 100, 50, 19, 19, 15], atol=1e-5
    )
    np.testing.assert_array_equal(
        success, [True, True, False, False, True, False, False]
    )


@pytest.mark.parametrize(
    'key,tolerances,state',
    [
        ('position_threshold', [10, 20], [10, 0, 5, 0, 0, 0, 0]),
        ('angle_threshold', [0.1, np.pi / 9], [0, 0, 0, 0, 0.25, 0, 0]),
    ],
)
def test_pusht_success_tolerances_do_not_scale_distance(
    key, tolerances, state
):
    jax = pytest.importorskip('jax')
    jnp = pytest.importorskip('jax.numpy')
    states = jnp.asarray([state] * 2, dtype=jnp.float32)
    contract = {'position_threshold': 20, 'angle_threshold': np.pi / 9}
    contract[key] = jnp.asarray(tolerances)
    _, distances, success = jax.jit(_metric_engine('pusht')._metrics)(
        states, jnp.zeros_like(states), contract
    )
    assert distances[0] == distances[1] > 0
    np.testing.assert_array_equal(success, [False, True])


def test_pusht_distance_cannot_be_overridden():
    options = swm.World._task_reset_options(protocol().tasks[0])
    options['task_contract'] = {'distance_metric': 'pusht-state7-l2'}
    with pytest.raises(ValueError, match='unsupported task_contract'):
        task_inputs('pusht', options)


@integration
def test_first_success_inside_repeated_control_freezes_outcome():
    import jax.numpy as jnp

    engine = _Engine.__new__(_Engine)
    engine.name = 'reacher'
    engine.adapter = SimpleNamespace(
        restore=lambda inputs: jnp.zeros((1, 2)),
        vector=lambda state: state,
        advance=lambda state, action, contract: (
            state + action,
            jnp.zeros(state.shape[0], dtype=bool),
        ),
    )
    result, simulator_state = engine._run(
        {'goal': jnp.asarray([[0.1, 0.0]])},
        {'repeat': jnp.asarray([2]), 'threshold': jnp.asarray([0.05])},
        jnp.asarray([[[0.1, 0], [1, 0], [-1, 0]]]),
        jnp.asarray([3]),
    )
    states, success, distances, _, lengths, paths, controls, _, rewards = (
        result
    )
    np.testing.assert_allclose(states, [[0.1, 0]])
    np.testing.assert_allclose(simulator_state, states)
    np.testing.assert_array_equal(success, [True])
    np.testing.assert_array_equal(lengths, [1])
    np.testing.assert_array_equal(distances, [0])
    np.testing.assert_allclose(paths, [0.1])
    np.testing.assert_allclose(controls, [0.01])
    np.testing.assert_allclose(rewards, [1])


@integration
def test_completed_task_retains_terminal_infos_while_other_task_runs():
    p = protocol()
    world = world_for(p, pixels=True, cap=5)
    try:
        world._reset_from_protocol(p, 5)
        active = np.ones(2, bool)
        terminal = None
        for _ in range(5):
            _, rewards, done, truncated, infos = world.envs.step(
                torch.tensor([[0.5, 0], [0, 0]], device=DEVICE), mask=active
            )
            if not active[0]:
                assert rewards[0] == 0
                assert not done[0] and not truncated[0]
            if done[0] and terminal is None:
                terminal = {
                    key: value[0].clone()
                    if torch.is_tensor(value)
                    else value[0].copy()
                    for key, value in infos.items()
                }
            active &= ~(done | truncated)
        assert terminal is not None
        assert infos['terminated'][0]
        assert infos['step_idx'][0, 0] < infos['step_idx'][1, 0] == 5
        for key, value in terminal.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(infos[key][0], value)
            else:
                np.testing.assert_array_equal(infos[key][0], value)
    finally:
        world.close()


@integration
def test_reacher_success_on_first_repeat_retains_physics_and_pixels():
    if DEVICE == 'cpu':
        pytest.skip('MJX rendering requires CUDA')
    from dataclasses import replace

    import jax
    import jax.numpy as jnp

    p = protocol('reacher', count=1)
    task = p.tasks[0]
    payload = dict(task.options)['reacher_task']
    payload.update(start_qpos=[0, 0], start_qvel=[1, 1])
    task = replace(task, start=(0, 0))
    p = replace(p, tasks=(task,))
    world = world_for(p, pixels=True)
    try:
        world._reset_from_protocol(p, 2)
        pool = world.envs
        engine = pool._engine(1)
        first = jax.jit(engine.adapter.advance)(
            pool._state,
            jax.device_put(jnp.zeros((1, 2)), pool.jax_device),
            pool._contract,
        )
        goal = tuple(np.asarray(first.qpos)[0].tolist())
        payload.update(
            goal_qpos=goal, goal_qvel=np.asarray(first.qvel)[0].tolist()
        )
        task = replace(
            task,
            goal=goal,
            options=(
                ('reacher_task', payload),
                ('task_contract', {'threshold': 0.001}),
            ),
        )
        world._reset_from_protocol(replace(p, tasks=(task,)), 2)
        _, _, done, _, infos = pool.step(torch.zeros((1, 2), device=DEVICE))
        assert done.all()
        np.testing.assert_allclose(np.asarray(pool._state.qpos), [goal])
        np.testing.assert_allclose(
            np.asarray(pool._state.qvel), np.asarray(first.qvel), rtol=1e-5
        )
        torch.testing.assert_close(infos['pixels'], infos['goal'])
        assert infos['distance_to_target'].item() < 0.001
    finally:
        world.close()


@integration
@pytest.mark.parametrize('device', [None, 'cuda'])
def test_implicit_cuda_uses_current_torch_device(device):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip('requires two CUDA devices')
    import jax

    jax.local_devices(backend='gpu')
    previous = torch.cuda.current_device()
    world = None
    try:
        torch.cuda.set_device(1)
        p = protocol(count=1)
        world = swm.World(p.environment, 1, add_pixels=False, device=device)
        world._reset_from_protocol(p, 2)
        assert world.envs.device == torch.device('cuda:1')
        assert world.envs.jax_device == jax.local_devices(backend='gpu')[1]
        plans = torch.zeros((1, 1, 2, 2), device='cuda:1')
        outcome = world.envs.rollout(plans)
        assert outcome.final_observations.device == plans.device
        assert outcome.final_distances.device == plans.device
    finally:
        if world is not None:
            world.close()
        torch.cuda.set_device(previous)


@integration
@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube'])
def test_frozen_reference_plans_succeed(name):
    if name != 'pusht' and DEVICE == 'cpu':
        pytest.skip('MJX integration runs on CUDA')
    p = EvaluationProtocol.read(
        Path(__file__).parent / 'data/envx_tasks' / (name + '.json')
    )
    references = [dict(task.options)['reference_actions'] for task in p.tasks]
    lengths = [len(actions) for actions in references]
    budget = max(lengths)
    world = world_for(p, cap=budget)
    try:
        world._reset_from_protocol(p, budget)
        plans = torch.zeros(
            1,
            len(p.tasks),
            budget,
            world.envs.single_action_space.shape[0],
            device=DEVICE,
        )
        for i, actions in enumerate(references):
            plans[0, i, : len(actions)] = torch.tensor(actions, device=DEVICE)
        for _ in range(3):
            outcome = world.envs.rollout(
                plans, limits=np.asarray([lengths], np.int32)
            )
            assert outcome.successes.all().item()
    finally:
        world.close()


@integration
@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube'])
def test_reset_fidelity_population_order_independence_and_budget(name):
    if name != 'pusht' and DEVICE == 'cpu':
        pytest.skip('MJX integration runs on CUDA')
    p = protocol(name)
    world = world_for(p)
    try:
        world._reset_from_protocol(p, 5)
        pool = world.envs
        state = pool._state
        if name == 'cube':
            np.testing.assert_array_equal(
                np.asarray(state.qpos),
                np.asarray(
                    [dict(t.options)['cube_qpos'] for t in p.tasks], np.float32
                ),
            )
            np.testing.assert_array_equal(
                np.asarray(state.qvel),
                np.asarray(
                    [dict(t.options)['cube_qvel'] for t in p.tasks], np.float32
                ),
            )
        elif name == 'reacher':
            np.testing.assert_array_equal(
                np.asarray(state.qpos),
                np.asarray([t.start for t in p.tasks], np.float32),
            )
            np.testing.assert_array_equal(
                np.asarray(state.qvel),
                np.asarray([[0.3, -0.2]] * 2, np.float32),
            )
        else:
            torch.testing.assert_close(
                world.infos['state'][:, 0].cpu(),
                torch.tensor([t.start for t in p.tasks]),
            )
        plans = torch.zeros(
            3, 2, 5, world.envs.single_action_space.shape[0], device=DEVICE
        )
        plans[0, :, :, 0] = 0.3
        plans[1, :, :, 0] = -0.3
        plans[2, :, :, 1] = 0.2
        combined = pool.rollout(plans)
        assert not torch.allclose(
            combined.final_observations[0], combined.final_observations[1]
        )
        for i in range(3):
            single = pool.rollout(plans[i : i + 1])
            torch.testing.assert_close(
                combined.final_observations[i],
                single.final_observations[0],
                rtol=2e-4,
                atol=2e-4,
            )
        from dataclasses import replace

        reversed_protocol = replace(p, tasks=tuple(reversed(p.tasks)))
        world._reset_from_protocol(reversed_protocol, 5)
        reordered = pool.rollout(plans.flip(1))
        torch.testing.assert_close(
            combined.final_distances,
            reordered.final_distances.flip(1),
            rtol=2e-4,
            atol=2e-4,
        )
        world._reset_from_protocol(p, 5)
        limited = pool.rollout(plans, max_steps=2)
        assert torch.all(limited.lengths <= 2)
        assert (
            combined.final_distances.device.type == torch.device(DEVICE).type
        )
        assert world.infos['task_key'] == [[k] for k in p.task_keys]
    finally:
        world.close()
        world.close()
    assert world.infos == {}
    assert world.envs._state is None
    assert not world.envs._engines
    with pytest.raises(RuntimeError, match='closed'):
        world._reset_from_protocol(p, 5)


@integration
@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube'])
def test_goal_pixels_are_rendered_from_restored_goal_state(name):
    if name != 'pusht' and DEVICE == 'cpu':
        pytest.skip('MJX rendering requires CUDA')
    p = protocol(name)
    world = world_for(p, pixels=True)
    try:
        world._reset_from_protocol(p, 3)
        pixels, goal = world.infos['pixels'], world.infos['goal']
        assert pixels.shape == goal.shape == (2, 1, 16, 16, 3)
        assert not torch.equal(pixels, goal)
        pool = world.envs
        renderer = pool._engine(2, render=True)
        expected = torch.from_dlpack(
            renderer.render(renderer.restore(pool._inputs(which=1)))
        )
        torch.testing.assert_close(
            goal[:, 0].float(),
            expected.float(),
            rtol=0,
            atol=0 if name == 'pusht' else 2,
        )
    finally:
        world.close()


@integration
def test_full_population_allocation_failure_propagates_without_retry(
    monkeypatch,
):
    p = protocol()
    world = world_for(p)
    try:
        world._reset_from_protocol(p, 2)
        counts = []
        failure = RuntimeError('simulator device allocation failed')

        def allocate(count):
            counts.append(count)
            raise failure

        monkeypatch.setattr(world.envs, '_engine', allocate)
        plans = torch.zeros(17, 2, 2, 2, device=DEVICE)
        with pytest.raises(RuntimeError) as caught:
            world.envs.rollout(plans)
        assert caught.value is failure
        assert counts == [34]
    finally:
        world.close()


class TinyModel(nn.Module):
    def __init__(self, direction=1.0):
        super().__init__()
        self.direction = nn.Parameter(
            torch.tensor(direction), requires_grad=False
        )

    def encode(self, value):
        key = 'pixels' if 'pixels' in value else 'state'
        pixels = value[key].float()
        return {'emb': pixels.flatten(2).mean(-1, keepdim=True)}

    def rollout_from_embeddings(
        self,
        emb,
        action_sequence,
        action_history=None,
        history_size=None,
        *,
        terminal_only=False,
    ):
        delta = action_sequence.sum(-1, keepdim=True)
        future = emb[:, None, -1:] + self.direction * delta.cumsum(2)
        if terminal_only:
            return future[:, :, -1]
        return torch.cat(
            (emb[:, None].expand(-1, action_sequence.size(1), -1, -1), future),
            dim=2,
        )


def attach_policy(
    world, *, horizon=4, receding=4, action_block=1, direction=1.0, device=None
):
    device = DEVICE if device is None else device
    model = TinyModel(direction).to(device)
    solver = FastCEMSolver(
        ShootingCostEvaluator(model, GoalMSE()),
        batch_size=world.num_envs,
        num_samples=4,
        n_steps=1,
        topk=2,
        device=device,
        compile_kernel=False,
    )
    world.set_policy(
        swm.policy.WorldModelPolicy(
            solver=solver,
            config=swm.PlanConfig(
                horizon=horizon,
                receding_horizon=receding,
                action_block=action_block,
            ),
        )
    )
    return solver


class RepeatedPopulation:
    backend = 'test-functional-vmap'
    compiled = False

    def __init__(self, model, size):
        self.model, self.population_size = model, size

    def forward(self, *args, module, population_in_dims=None, **kwargs):
        from torch.func import functional_call, stack_module_state, vmap

        parameters, buffers = stack_module_state(
            [deepcopy(module) for _ in range(self.population_size)]
        )

        def call(parameters, buffers, *member_args):
            return functional_call(
                module, (parameters, buffers), member_args, kwargs, strict=True
            )

        return vmap(
            call, in_dims=(0, 0, *((population_in_dims,) * len(args)))
        )(parameters, buffers, *args)


@integration
@pytest.mark.parametrize('name', ['two-room', 'pusht', 'reacher', 'cube'])
@pytest.mark.parametrize('opaque', [False, True])
def test_member_protocols_match_individual_worlds_in_one_physics_batch(
    name, opaque, monkeypatch
):
    if name in ('reacher', 'cube') and DEVICE == 'cpu':
        pytest.skip('MJX rendering requires CUDA')
    p = protocol(name)
    protocols = (p, replace(p, tasks=tuple(reversed(p.tasks))), p)
    worlds = [world_for(p, pixels=True) for _ in protocols]
    solvers = [attach_policy(w) for w in worlds]
    many = (
        swm.ManyWorlds.from_population(worlds[0], population_size=3)
        if opaque
        else swm.ManyWorlds(worlds)
    )
    rollouts = []
    original = worlds[0].envs._with_num_envs

    def make_pool(count):
        pool = original(count)
        rollout = pool.rollout

        def run(actions):
            rollouts.append(tuple(actions.shape))
            return rollout(actions)

        monkeypatch.setattr(pool, 'rollout', run)
        return pool

    monkeypatch.setattr(worlds[0].envs, '_with_num_envs', make_pool)
    population = (
        RepeatedPopulation(solvers[0].cost.model, 3) if opaque else None
    )
    try:
        for invalid in (protocols[:2], (p, replace(p, tasks=p.tasks[:1]), p)):
            with pytest.raises(ValueError):
                many.evaluate(
                    invalid,
                    solver=solvers[0],
                    population=population,
                    eval_budget=4,
                )
        actual = many.evaluate(
            protocols, solver=solvers[0], population=population, eval_budget=4
        )
        assert rollouts == [
            (1, 6, 4, worlds[0].envs.single_action_space.shape[0])
        ]
        assert many.bootstrap_simulator_count == 6
        assert actual.task_final_distances.shape == (3, 2)
        for index, (world, member_protocol) in enumerate(
            zip(worlds, protocols, strict=True)
        ):
            plans = []
            world.policy.on_plan = lambda event, plans=plans: plans.append(
                event['selected_plan']
            )
            expected = world.evaluate(protocol=member_protocol, eval_budget=4)
            assert (
                actual.evaluations[index].protocol_digest
                == member_protocol.digest
            )
            assert (
                actual.evaluations[index].task_keys
                == member_protocol.task_keys
            )
            assert (
                actual.evaluations[index].controller_seeds
                == member_protocol.controller_seeds
            )
            torch.testing.assert_close(
                actual.environment_actions[index],
                plans[0],
                rtol=2e-4,
                atol=2e-4,
            )
            torch.testing.assert_close(
                actual.task_final_distances[index],
                world.infos['distance_to_target'].reshape(-1),
                rtol=2e-4,
                atol=2e-4,
            )
            assert [e.length for e in actual.evaluations[index].episodes] == [
                e.length for e in expected.episodes
            ]
        pool = many._member_envs
        many.close()
        many.close()
        assert pool._closed
        with pytest.raises(RuntimeError, match='closed'):
            many.evaluate(
                protocols,
                solver=solvers[0],
                population=population,
                eval_budget=4,
            )
    finally:
        many.close()
        for world in worlds:
            world.close()


@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube'])
def test_omitted_world_device_follows_cpu_planner_without_cuda(name):
    p = protocol(name)
    world = swm.World(p.environment, len(p.tasks), add_pixels=False)
    try:
        attach_policy(world, device='cpu')
        assert world.envs.device == torch.device('cpu')
    finally:
        world.close()


def test_explicit_world_device_is_not_overridden_by_policy():
    world = swm.World('swm/PushT-v1', 1, add_pixels=False, device='cpu')
    policy = SimpleNamespace(
        solver=SimpleNamespace(device=torch.device('cuda:1')),
        set_env=lambda env: None,
    )
    try:
        world.set_policy(policy)
        assert world.envs.device == torch.device('cpu')
    finally:
        world.close()


@integration
def test_classic_cem_uses_world_step_loop(monkeypatch):
    from stable_worldmodel.planning import CEMSolver

    class Cost:
        def get_cost(self, info, actions):
            return actions.square().sum((-1, -2))

    p = protocol()
    world = world_for(p)
    solver = CEMSolver(Cost(), num_samples=4, n_steps=1, topk=2, device=DEVICE)
    world.set_policy(
        swm.policy.WorldModelPolicy(
            solver, swm.PlanConfig(horizon=2, receding_horizon=2)
        )
    )

    def unexpected(*args, **kwargs):
        raise AssertionError('complete-plan execution requires FastCEM')

    monkeypatch.setattr(world.policy, '_get_action_plan', unexpected)
    try:
        result = world.evaluate(protocol=p, eval_budget=2)
        assert result.task_keys == p.task_keys
        assert all(row.length == 2 for row in result.episodes)
    finally:
        world.close()


@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube'])
def test_policy_attachment_does_not_construct_either_simulator(
    name, monkeypatch
):
    def unexpected(*args, **kwargs):
        raise AssertionError('policy attachment must only need control spaces')

    monkeypatch.setattr('stable_worldmodel.world.world._make_env', unexpected)
    monkeypatch.setattr('stable_worldmodel.world.envx._Engine', unexpected)
    world = world_for(protocol(name))
    try:
        attach_policy(world)
        assert world.num_envs == 2
        assert world.policy.env.single_action_space.shape == (
            5 if name == 'cube' else 2,
        )
    finally:
        world.close()


class DefaultTaskEnv(gym.Env):
    """Distinguish the ordinary environment task from frozen task execution."""

    action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
    observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def __init__(self):
        self.options = []
        self.closed = False

    def reset(self, *, seed=None, options=None):
        self.options.append(options)
        return np.zeros(2, np.float32), {'terminated': False}

    def step(self, action):
        return np.zeros(2, np.float32), 0.0, False, True, {'terminated': False}

    def close(self):
        self.closed = True


@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube', 'two-room'])
def test_unsupported_workflows_cannot_switch_to_gym(name, monkeypatch):
    p = protocol(name)
    world = world_for(p)
    pool = world.envs

    def unexpected(*args, **kwargs):
        raise AssertionError('legacy physics must never execute')

    monkeypatch.setattr(
        'stable_worldmodel.world.env_pool.EnvPool.step', unexpected
    )
    try:
        assert world.execution_backend == 'envx'
        with pytest.raises(NotImplementedError, match='EvaluationProtocol'):
            world.evaluate(episodes=2)
        with pytest.raises(NotImplementedError, match='EvaluationProtocol'):
            world.evaluate(dataset=object())
        with pytest.raises(NotImplementedError, match='collect'):
            world.collect(writer=object(), episodes=1)
        assert world.envs is pool
        assert world.execution_backend == 'envx'
    finally:
        world.close()


@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube'])
def test_missing_envx_cannot_fall_back_to_gym(name, monkeypatch):
    import sys

    def unexpected(*args, **kwargs):
        raise AssertionError('legacy simulator construction is forbidden')

    monkeypatch.setattr('stable_worldmodel.world.world._make_env', unexpected)
    monkeypatch.setitem(sys.modules, 'envx', None)
    p = protocol(name)
    world = world_for(p)
    world.set_policy(swm.policy.RandomPolicy(seed=0))
    try:
        with pytest.raises(ImportError, match='requires Python'):
            world.evaluate(protocol=p, eval_budget=2)
        assert world.execution_backend == 'envx'
    finally:
        world.close()


@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube', 'two-room'])
def test_unsupported_wrappers_do_not_construct_legacy_simulators(
    name, monkeypatch
):
    def unexpected(*args, **kwargs):
        raise AssertionError('legacy simulator construction is forbidden')

    monkeypatch.setattr('stable_worldmodel.world.world._make_env', unexpected)
    with pytest.raises(ValueError, match='Gym wrappers'):
        world_for(protocol(name), extra_wrappers=[gym.Wrapper])


def test_discrete_pusht_cannot_use_the_legacy_simulator(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError('legacy simulator construction is forbidden')

    monkeypatch.setattr('stable_worldmodel.world.world._make_env', unexpected)
    with pytest.raises(NotImplementedError, match='discrete PushT'):
        swm.World('swm/PushT-Discrete-v1', 1, add_pixels=False)


def test_other_environments_keep_their_existing_interfaces(monkeypatch):
    envs = [DefaultTaskEnv(), DefaultTaskEnv()]
    pending = iter(envs)
    monkeypatch.setattr(
        'stable_worldmodel.world.world._make_env',
        lambda *a, **kw: next(pending),
    )
    world = swm.World('test/Other-v0', 2, add_pixels=False)
    world.set_policy(swm.policy.RandomPolicy(seed=0))
    try:
        assert world.evaluate(episodes=2, seed=0)['success_rate'] == 0
    finally:
        world.close()
    assert all(env.closed for env in envs)


@integration
@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube'])
def test_protocol_evaluation_never_returns_to_a_legacy_pool(name, monkeypatch):
    if name in ('reacher', 'cube') and DEVICE == 'cpu':
        pytest.skip('MJX integration requires CUDA')

    def unexpected(*args, **kwargs):
        raise AssertionError('legacy simulator construction is forbidden')

    monkeypatch.setattr('stable_worldmodel.world.world._make_env', unexpected)
    p = protocol(name)
    world = world_for(p)
    pool = world.envs
    world.set_policy(swm.policy.RandomPolicy(seed=0))
    try:
        result = world.evaluate(protocol=p, eval_budget=2)
        assert result.task_keys == p.task_keys
        with pytest.raises(NotImplementedError, match='EvaluationProtocol'):
            world.evaluate(episodes=2)
        assert world.envs is pool
        assert world.policy.env is pool
        assert world.execution_backend == 'envx'
    finally:
        world.close()


@integration
@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube', 'two-room'])
def test_blocked_plan_executes_25_controls_in_one_planning_call(name):
    if name in ('reacher', 'cube') and DEVICE == 'cpu':
        pytest.skip('MJX rendering requires CUDA')
    p = protocol(name)
    worlds = [world_for(p, pixels=True, cap=25) for _ in range(2)]
    solvers = [
        attach_policy(w, horizon=5, receding=5, action_block=5) for w in worlds
    ]
    try:
        result = worlds[0].evaluate(protocol=p, eval_budget=25)
        assert result.metadata['planning_calls'] == 1
        assert all(row.length <= 25 for row in result.episodes)
        many = swm.ManyWorlds(worlds)
        result = many.evaluate(p, solver=solvers[0], eval_budget=25)
        assert result.planning_calls == 1
        assert result.environment_actions.shape == (
            2,
            2,
            25,
            5 if name == 'cube' else 2,
        )
        assert all(
            row.length <= 25
            for ev in result.evaluations
            for row in ev.episodes
        )
    finally:
        for world in worlds:
            world.close()


@integration
@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube', 'two-room'])
def test_public_world_and_manyworlds_evaluation(name, monkeypatch):
    if name in ('reacher', 'cube') and DEVICE == 'cpu':
        pytest.skip('MJX rendering requires CUDA')

    def unexpected(*args, **kwargs):
        raise AssertionError('legacy physics must never execute')

    monkeypatch.setattr(
        'stable_worldmodel.world.env_pool.EnvPool.step', unexpected
    )
    monkeypatch.setattr(
        'stable_worldmodel.envs.two_room.env.TwoRoomEnv.step', unexpected
    )
    p = protocol(name)
    if name == 'pusht':
        tasks = []
        for task in p.tasks:
            goal = (*task.goal[:2], 280, 250, np.pi / 6, 0, 0)
            options = dict(task.options)
            options['goal_state'] = goal
            tasks.append(
                replace(task, goal=goal, options=tuple(options.items()))
            )
        p = replace(p, tasks=tuple(tasks))
    worlds = [world_for(p, pixels=True), world_for(p, pixels=True)]
    solvers = [
        attach_policy(w, direction=float(1 - i * 2))
        for i, w in enumerate(worlds)
    ]
    many = swm.ManyWorlds(worlds)
    try:
        events = []
        worlds[0].policy.on_plan = events.append
        result = worlds[0].evaluate(protocol=p, eval_budget=4)
        assert result.task_keys == p.task_keys
        assert result.metadata['planning_calls'] == len(events) == 1
        assert all(1 <= row.length <= 4 for row in result.episodes)
        if name == 'pusht':
            import jax.numpy as jnp

            states = torch.as_tensor(worlds[0].infos['state'])[:, -1]
            goals = states.new_tensor([task.goal for task in p.tasks])
            _, expected, _ = _metric_engine(name)._metrics(
                jnp.asarray(states.cpu().numpy()),
                jnp.asarray(goals.cpu().numpy()),
                {'position_threshold': 20, 'angle_threshold': np.pi / 9},
            )
            torch.testing.assert_close(
                worlds[0].infos['distance_to_target'].reshape(-1).cpu(),
                torch.tensor(np.asarray(expected)),
            )
        population = many.evaluate(p, solver=solvers[0], eval_budget=4)
        assert population.task_final_distances.shape == (2, 2)
        expected = -population.task_final_distances.mean(1)
        if name == 'two-room':
            expected = 1 + expected / np.hypot(224, 224)
        torch.testing.assert_close(population.scores, expected)
        assert all(
            value.task_keys == p.task_keys for value in population.evaluations
        )
    finally:
        many.close()


@integration
def test_two_room_world_uses_the_plan_cuda_device():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip('requires two CUDA devices')
    previous = torch.cuda.current_device()
    world = None
    try:
        torch.cuda.set_device(1)
        p = protocol('two-room', count=1)
        world = swm.World(
            p.environment, 1, image_shape=(16, 16), device='cuda'
        )
        attach_policy(world, horizon=2, receding=2, device='cuda:1')
        result = world.evaluate(protocol=p, eval_budget=2)
        assert result.metadata['simulator_backend'] == 'envx'
        assert world.actions.device == torch.device('cuda:1')
        assert world.infos['state'].device == world.actions.device
        assert world.envs._rollout.device.id == 1
    finally:
        if world is not None:
            world.close()
        torch.cuda.set_device(previous)


@integration
@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube', 'two-room'])
def test_omitted_world_device_follows_planner_for_world_and_population(name):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip('requires two CUDA devices')
    previous = torch.cuda.current_device()
    worlds = []
    try:
        torch.cuda.set_device(0)
        p = protocol(name)
        for _ in range(2):
            world = swm.World(
                p.environment,
                len(p.tasks),
                image_shape=(16, 16),
                max_episode_steps=2,
            )
            worlds.append(world)
            attach_policy(world, horizon=2, receding=2, device='cuda:1')
        result = worlds[0].evaluate(protocol=p, eval_budget=2)
        assert result.metadata['simulator_backend'] == 'envx'
        assert worlds[0].actions.device == torch.device('cuda:1')
        assert worlds[0].infos['state'].device == torch.device('cuda:1')
        many = swm.ManyWorlds(worlds)
        result = many.evaluate(
            p, solver=worlds[0].policy.solver, eval_budget=2
        )
        assert result.task_final_distances.device == torch.device('cuda:1')
        assert result.scores.device == torch.device('cuda:1')
    finally:
        for world in worlds:
            world.close()
        torch.cuda.set_device(previous)


@integration
@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube', 'two-room'])
def test_complete_plan_preserves_last_transition_fields(name, monkeypatch):
    if name in ('reacher', 'cube') and DEVICE == 'cpu':
        pytest.skip('MJX rendering requires CUDA')
    p = protocol(name)
    world = world_for(p, pixels=True, cap=4)
    solver = attach_policy(world)
    plan = torch.zeros(
        len(p.tasks), 4, world.envs.single_action_space.shape[0], device=DEVICE
    )
    plan[:, :, 0] = torch.tensor([0.1, 0.2, 0.3, 0.4], device=DEVICE)
    if name == 'pusht':
        plan[0, :, 0] = 0.5
        plan[1] = 0

    def fixed_plan(info, init_action=None, **kwargs):
        return {'actions': plan}

    monkeypatch.setattr(solver, 'solve', fixed_plan)
    try:
        fast = world.evaluate(protocol=p, eval_budget=4)
        rewards, actions = world.rewards.copy(), world.actions.clone()
        terminal_actions = world.infos['action'].clone()
        assert actions.shape == (len(p.tasks), plan.shape[-1])
        if name == 'two-room':
            torch.testing.assert_close(actions, plan[:, -1])
            np.testing.assert_array_equal(rewards, np.zeros(len(p.tasks)))
            return
        recorded = world.evaluate(protocol=p, eval_budget=4, record=True)
        np.testing.assert_allclose(
            rewards, world.rewards, rtol=2e-4, atol=2e-4
        )
        torch.testing.assert_close(actions, world.actions, equal_nan=True)
        torch.testing.assert_close(terminal_actions, world.infos['action'])
        assert [row.length for row in fast.episodes] == [
            row.length for row in recorded.episodes
        ]
        np.testing.assert_allclose(
            [row.episode_return for row in fast.episodes],
            [row.episode_return for row in recorded.episodes],
            rtol=2e-4,
            atol=2e-4,
        )
        if name == 'pusht':
            assert fast.episodes[0].success and fast.episodes[0].length < 4
            assert recorded.episodes[1].length == 4
    finally:
        world.close()


@integration
@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube'])
def test_world_mpc_and_records_support_other_budgets(name, tmp_path):
    if name != 'pusht' and DEVICE == 'cpu':
        pytest.skip('MJX rendering requires CUDA')
    p = protocol(name)
    world = world_for(p, pixels=True)
    attach_policy(world, horizon=2, receding=1)
    try:
        result = world.evaluate(
            protocol=p,
            eval_budget=3,
            record=True,
            backend='recorded',
            video=tmp_path,
        )
        assert result.backend == 'recorded'
        assert result.protocol_digest == p.digest
        assert result.task_keys == p.task_keys
        assert result.controller_seeds == p.controller_seeds
        assert len(list(tmp_path.rglob('*.mp4'))) == len(p.tasks)
        assert len(result.model_queries) >= 1
        assert all(len(row.steps) == row.length for row in result.episodes)
        assert all(row.length <= 3 for row in result.episodes)
    finally:
        world.close()


@integration
@pytest.mark.parametrize('name', ['pusht', 'reacher', 'cube'])
def test_population_model_and_success_scoring(name):
    if name != 'pusht' and DEVICE == 'cpu':
        pytest.skip('MJX rendering requires CUDA')
    from dataclasses import replace

    from torch.func import functional_call, stack_module_state, vmap

    p = replace(protocol(name), metadata=(('score', 'success'),))
    world = world_for(p, pixels=True, cap=25)
    solver = attach_policy(world, horizon=5, receding=5, action_block=5)

    class Population:
        model = solver.cost.model
        population_size = 3
        backend = 'test-functional-vmap'
        compiled = False

        def forward(self, *args, module, **kwargs):
            parameters, buffers = stack_module_state(
                [deepcopy(module) for _ in range(self.population_size)]
            )

            def call(parameters, buffers):
                return functional_call(
                    module, (parameters, buffers), args, kwargs, strict=True
                )

            return vmap(call)(parameters, buffers)

    many = swm.ManyWorlds.from_population(world, population_size=3)
    try:
        result = many.evaluate(
            p, solver=solver, population=Population(), eval_budget=25
        )
        assert result.planning_calls == 1
        assert result.task_final_distances.shape == (3, 2)
        assert result.population_backend == 'test-functional-vmap'
        torch.testing.assert_close(
            result.scores, result.task_successes.float().mean(1)
        )
    finally:
        many.close()


@integration
def test_pusht_complete_velocity_and_integer_state_restore():
    from dataclasses import replace

    p = protocol(count=1)
    task = p.tasks[0]
    options = dict(task.options)
    options['simulator_state'] = {
        'start': {
            'qpos': task.start,
            'qvel': [2, -3, 0.4],
            'last_action': [120, 130],
            'n_contacts': 3,
            'time': 7,
        }
    }
    p = replace(p, tasks=(replace(task, options=tuple(options.items())),))
    world = world_for(p)
    try:
        world._reset_from_protocol(p, 4)
        state = world.envs._state
        np.testing.assert_allclose(np.asarray(state.block_vel), [[2, -3]])
        np.testing.assert_allclose(np.asarray(state.block_angular_vel), [0.4])
        np.testing.assert_allclose(np.asarray(state.last_action), [[120, 130]])
        assert np.asarray(state.time).dtype == np.int32
        assert np.asarray(state.n_contacts).dtype == np.int32
        np.testing.assert_array_equal(state.time, [7])
    finally:
        world.close()


@integration
def test_mixed_physics_intervals_are_rejected():
    from dataclasses import replace

    p = protocol()
    changed = replace(
        p.tasks[1],
        options=(*p.tasks[1].options, ('task_contract', {'repeat': 2})),
    )
    p = replace(p, tasks=(p.tasks[0], changed))
    world = world_for(p)
    try:
        with pytest.raises(ValueError, match='share one physics repeat'):
            world._reset_from_protocol(p, 4)
    finally:
        world.close()


@integration
@pytest.mark.parametrize('name', ['two-room', 'pusht', 'reacher', 'cube'])
def test_fixed_task_pool_reuses_preparation_with_ordinary_evaluate(
    name, monkeypatch
):
    if name in ('reacher', 'cube') and DEVICE == 'cpu':
        pytest.skip('MJX integration requires CUDA')
    p = protocol(name)
    world = world_for(p, pixels=True)
    solver = attach_policy(world)
    baseline = swm.ManyWorlds.from_population(world, population_size=2)
    cached = swm.ManyWorlds.from_population(
        world, population_size=2, task_pool=p
    )
    population = RepeatedPopulation(solver.cost.model, 2)
    protocols = (p, p)
    try:
        expected = baseline.evaluate(
            protocols,
            solver=solver,
            population=population,
            eval_budget=4,
        )
        first = cached.evaluate(
            protocols,
            solver=solver,
            population=population,
            eval_budget=4,
        )
        assert cached.bootstrap_simulator_count == len(p.tasks)

        def unexpected(*args, **kwargs):
            pytest.fail(
                'warm cached evaluation must not reset, render or preprocess'
            )

        monkeypatch.setattr(EnvXPool, 'reset', unexpected)
        monkeypatch.setattr(world.policy, '_prepare_info', unexpected)
        # Both shared and per-member protocol forms keep the ordinary interface.
        for assigned in (protocols, p):
            actual = cached.evaluate(
                assigned,
                solver=solver,
                population=population,
                eval_budget=4,
            )
            torch.testing.assert_close(
                actual.planned_actions, expected.planned_actions
            )
            torch.testing.assert_close(
                actual.task_final_distances,
                expected.task_final_distances,
                atol=1e-3,
                rtol=0,
            )
            torch.testing.assert_close(
                actual.task_successes, first.task_successes
            )
            assert cached.bootstrap_simulator_count == 0
    finally:
        cached.close()
        baseline.close()
    assert cached._task_cache is None


@integration
def test_task_cache_selects_matching_state_and_keeps_controller_rng_fresh():
    p = protocol('two-room')
    world = world_for(p, pixels=True)
    attach_policy(world)
    many = swm.ManyWorlds.from_population(
        world, population_size=2, task_pool=p
    )
    try:
        first_info, first_state = many._reset_cached_protocols((p, p))
        original = many._task_cache[0]['state'].clone()
        changed = replace(
            p,
            tasks=tuple(
                replace(
                    task,
                    controller_seed=100 + i,
                    _legacy_key=task._full_content_key,
                )
                for i, task in enumerate(p.tasks[::-1])
            ),
        )
        second_info, second_state = many._reset_cached_protocols(
            (changed, changed)
        )
        assert many.bootstrap_simulator_count == 0
        assert second_info['controller_seed'][0, :, 0].tolist() == [100, 101]
        assert not np.array_equal(
            first_state['inputs']['qpos'], second_state['inputs']['qpos']
        )
        actions = torch.zeros(1, 4, 4, 2, device=DEVICE)
        expected = many._member_envs.rollout(
            actions, initial_state=first_state
        )
        other = many._member_envs.rollout(actions, initial_state=second_state)
        actual = many._member_envs.rollout(actions, initial_state=first_state)
        assert not torch.equal(
            other.final_observations, expected.final_observations
        )
        torch.testing.assert_close(
            actual.final_observations, expected.final_observations
        )
        first_info['state'][0].zero_()
        torch.testing.assert_close(many._task_cache[0]['state'], original)
        assert first_info['controller_seed'][0, :, 0].tolist() == list(
            p.controller_seeds
        )
    finally:
        many.close()


@integration
@pytest.mark.parametrize(
    'field,value',
    [
        ('environment_seed', 90),
        ('observation_noise_seed', 90),
        ('start', (30.0, 30.0)),
        ('options', (('different', 1),)),
        ('dynamics_parameters', (('different', 1),)),
    ],
)
def test_task_cache_rejects_changed_task_before_preparing(
    field, value, monkeypatch
):
    p = protocol('two-room')
    world = world_for(p)
    attach_policy(world)
    many = swm.ManyWorlds.from_population(
        world, population_size=2, task_pool=p
    )

    def unexpected(*args, **kwargs):
        pytest.fail('unknown tasks must be rejected before preparation')

    monkeypatch.setattr(EnvXPool, 'reset', unexpected)
    changed = replace(
        p, tasks=(replace(p.tasks[0], **{field: value}), p.tasks[1])
    )
    try:
        with pytest.raises(
            ValueError, match='differs from the fixed task pool'
        ):
            many._reset_cached_protocols((p, changed))
        assert many._task_cache is None
    finally:
        many.close()


@integration
def test_task_cache_rejects_wrong_environment_and_duplicate_identities():
    p = protocol('two-room')
    world = world_for(p)
    attach_policy(world)
    try:
        with pytest.raises(ValueError, match='environment differs'):
            swm.ManyWorlds.from_population(
                world, population_size=2, task_pool=protocol('pusht')
            )
        first = replace(p.tasks[0], _legacy_key=p.tasks[0]._full_content_key)
        second = replace(p.tasks[0], controller_seed=999)
        second = replace(second, _legacy_key=second._full_content_key)
        duplicates = replace(p, tasks=(first, second))
        with pytest.raises(ValueError, match='duplicate task identities'):
            swm.ManyWorlds.from_population(
                world, population_size=2, task_pool=duplicates
            )
    finally:
        world.close()


@integration
@pytest.mark.parametrize('name', ['two-room', 'pusht', 'reacher', 'cube'])
def test_tensor_metrics_match_full_evaluation_without_reporting(
    name, monkeypatch
):
    if name in ('reacher', 'cube') and DEVICE == 'cpu':
        pytest.skip('MJX rendering requires CUDA')
    from stable_worldmodel.world import many_worlds

    pool = protocol(name)
    assigned = (pool, replace(pool, tasks=pool.tasks[::-1]))
    world = world_for(pool, pixels=True)
    solver = attach_policy(world)
    many = many_worlds.ManyWorlds.from_population(
        world, population_size=2, task_pool=pool
    )
    population = RepeatedPopulation(solver.cost.model, 2)
    kwargs = {'solver': solver, 'population': population, 'eval_budget': 4}

    def unexpected(*args, **kwargs):
        pytest.fail('tensor-only scoring must skip episode reporting')

    # Compare both reporting paths on one physical outcome. Running GPU
    # physics twice can introduce variation even with identical controller RNG.
    rollout = many._rollout_member_plans
    outcome = None

    def same_rollout(initial_state, actions):
        nonlocal outcome
        if outcome is None:
            outcome = rollout(initial_state, actions)
        return outcome

    monkeypatch.setattr(many, '_rollout_member_plans', same_rollout)
    try:
        expected = many.evaluate(assigned, **kwargs)
        assert isinstance(expected, many_worlds.ManyWorldsEvaluationResults)
        assert len(expected.evaluations) == 2
        monkeypatch.setattr(many_worlds, 'episodes_from_rollout', unexpected)
        actual = many.evaluate(assigned, tensors_only=True, **kwargs)
        assert isinstance(actual, swm.ManyWorldsTaskMetrics)
        for field in ('task_successes', 'task_final_distances'):
            torch.testing.assert_close(
                getattr(actual, field),
                getattr(expected, field),
                rtol=0,
                atol=0,
            )
        with pytest.raises(ValueError, match='per-step records'):
            many.evaluate(assigned, tensors_only=True, record=True, **kwargs)
    finally:
        many.close()
