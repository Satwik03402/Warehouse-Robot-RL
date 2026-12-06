"""Three-robot map, CQ detection, and training/save/replay integration."""
import json

import numpy as np
import pytest

from marl.arena import MultiRobotEnv
from marl.cq import CQLearner
from marl.grid import Grid
from marl.qlearning import TrainResult
from marl.replay import load_run, rollout
from scripts.train_three_agents import main


def test_warehouse_three_routes_are_reachable():
    grid = Grid.load('warehouse3')
    assert grid.free == Grid.load('warehouse').free
    assert len(grid.agents) == 3
    assert len({start for start, _ in grid.agents}) == 3
    for start, goal in grid.agents:
        assert grid.distances_to(goal)[grid.idx(start)] > 0


def test_three_way_collision_creates_coordination_rows_for_all_robots():
    grid = Grid(['...', '...', '...'])
    env = MultiRobotEnv(grid, starts=[(0, 1), (2, 1), (1, 0)],
                        goals=[(2, 2), (0, 2), (1, 2)])
    shape = (grid.n_states, 4)
    prior = TrainResult(np.zeros(shape), np.full(shape, 100),
                        np.zeros(shape), np.full(shape, 99.0),
                        np.array([], dtype=int), np.array([], dtype=bool))
    learners = [CQLearner(i, grid.n_states, 3, prior) for i in range(3)]
    actions = [0, 2, 1]  # All three target the center cell.
    for _ in range(21):
        pos = env.reset()
        done = env.done.copy()
        nxt, rewards, next_done, _, info = env.step(actions)
        assert info['collided'].tolist() == [True, True, True]
        assert np.array_equal(pos, nxt)
        for i, learner in enumerate(learners):
            learner.update(pos, done, actions[i], rewards[i], nxt, next_done)
    for i, learner in enumerate(learners):
        key = learner.key(pos, done)
        assert len(key) == 3 and key in learner.qj
        assert learner.qj[key][actions[i]] < 0
        assert np.array_equal(learner.q_local, prior.q)
        others_done = np.array([j != i for j in range(3)])
        assert learner.key(pos, others_done) == (int(pos[i]), grid.n_states, grid.n_states)


def test_three_agent_training_save_and_replay(tmp_path):
    # This verifies plumbing with tiny budgets, not policy convergence.
    out = tmp_path / 'run'
    main(['--episodes', '1', '--prior-episodes', '1', '--max-steps', '3',
          '--out', str(out)])
    path = out / 'warehouse3' / 'cq_seed0.npz'
    policies, meta = load_run(path)
    assert len(policies) == 3 and meta['map'] == 'warehouse3'
    assert len(meta['eval']['steps_per_robot']) == 3
    with np.load(path) as data:
        assert all(data[f'qj{i}_keys'].shape[1] == 3 for i in (1, 2, 3))
    config = json.loads((out / 'config.json').read_text())
    assert config['n_robots'] == 3
    env = MultiRobotEnv(Grid.load('warehouse3'), max_steps=3)
    frames = rollout(env, policies)
    assert len(frames) == 4
    assert all(len(frame['pos']) == 3 for frame in frames)
    assert 'steps_robot3' in (out / 'runs.csv').read_text()
    # Existing experiments cannot be silently overwritten or mixed.
    with pytest.raises(SystemExit):
        main(['--episodes', '1', '--out', str(out)])


@pytest.mark.parametrize('arguments', [['--episodes', '0'], ['--p-fail', '1.1']])
def test_invalid_training_parameters_are_rejected(arguments):
    with pytest.raises(SystemExit):
        main(arguments)
