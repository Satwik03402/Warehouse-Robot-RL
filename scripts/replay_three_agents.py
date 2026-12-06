"""Replay a saved three-robot CQ policy without a display.

    python -m scripts.replay_three_agents outputs/three_agents/warehouse3/cq_seed0.npz
    python -m scripts.replay_three_agents outputs/three_agents/warehouse3/cq_seed0.npz --render

Numbers are active robots; lowercase letters are goals. A finished robot leaves
the grid. --seed controls move failures; all actions are greedy learned actions.
"""
import argparse

import numpy as np

from marl.arena import MultiRobotEnv
from marl.grid import Grid
from marl.replay import load_run, rollout
from scripts.train_three_agents import positive_int


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model')
    parser.add_argument('--max-steps', type=positive_int)
    parser.add_argument('--seed', type=int, default=10_000)
    parser.add_argument('--render', action='store_true', help='print the grid at every step')
    args = parser.parse_args(argv)
    policies, meta = load_run(args.model)
    if len(policies) != 3:
        parser.error('model must contain exactly three robots')
    grid = Grid.load(meta['map'])
    if len(grid.agents) != 3:
        parser.error('model map must define exactly three robots')
    env = MultiRobotEnv(grid, p_fail=meta['p_fail'], seed=args.seed,
                        max_steps=args.max_steps or meta['max_steps'])
    frames = rollout(env, policies)
    for frame in frames if args.render else []:
        marks = {grid.cell(int(goal)): chr(ord('a') + i) for i, goal in enumerate(env.goals)}
        for i in np.flatnonzero(~frame['done']):
            marks[grid.cell(int(frame['pos'][i]))] = str(i + 1)
        coordinating = [i + 1 for i in range(3) if not frame['done'][i] and frame['coord'][i]]
        print(f'\nStep {frame["t"]}; coordinating={coordinating}; conflicts={frame["conflicts"]}')
        print(grid.render(marks))
    for i in range(3):
        arrival = next((f['t'] for f in frames if f['done'][i]), None)
        print(f'Robot {i + 1}: ' + (f'arrived at step {arrival}' if arrival is not None else 'did not arrive'))
    print(f'Success={bool(frames[-1]["done"].all())}; steps={frames[-1]["t"]}')


if __name__ == '__main__':
    main()
