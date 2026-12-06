"""Train three CQ robots in the warehouse using the existing N-robot implementation.

    python -m scripts.train_three_agents
    python -m scripts.train_three_agents --seeds 10 --p-fail 0.1 --out outputs/three_p01

Each robot learns a solo prior, then a sparse coordination table indexed by
(own cell, other robot 1 cell, other robot 2 cell). Finished robots use the
existing absent-cell sentinel. This is full joint-state CQ, not selective
pairwise expansion. The local tables stay frozen during coordination training.
Deterministic greedy policies can still livelock; success is measured, not assumed.

Outputs use the existing load_run format and include all three robots' metrics.
Use scripts.replay_three_agents for a headless ASCII replay; the older figure
and graphical replay scripts assume two robots.
"""
import argparse
import csv
import json
from pathlib import Path

from scripts.train_baselines import run_one, summarise


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--episodes', type=positive_int, default=10_000)
    parser.add_argument('--prior-episodes', type=positive_int, default=30_000)
    parser.add_argument('--seeds', type=positive_int, default=1)
    parser.add_argument('--max-steps', type=positive_int, default=500)
    parser.add_argument('--eval-episodes', type=positive_int, default=100)
    parser.add_argument('--p-fail', type=float, default=0.0)
    parser.add_argument('--out', type=Path, default=Path('outputs/three_agents'))
    args = parser.parse_args(argv)
    if not 0 <= args.p_fail <= 1:
        parser.error('--p-fail must be between 0 and 1')
    # Never combine experiments with different settings or overwrite trained runs.
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error('--out must be a new or empty directory')
    args.out.mkdir(parents=True, exist_ok=True)
    params = dict(episodes=args.episodes, prior_episodes=args.prior_episodes,
                  max_steps=args.max_steps, eval_episodes=args.eval_episodes,
                  p_fail=args.p_fail, out=str(args.out), alpha=0.05, epsilon=0.1,
                  gamma=0.95, q_init=0.0, prior_q_init=20.0,
                  prior_start_mode='random', noise_sigma=1.0,
                  window=20, min_samples=10, confidence=0.99, joint_bootstrap=False)
    (args.out / 'config.json').write_text(
        json.dumps(dict(params, maps=['warehouse3'], methods=['cq'],
                        seeds=args.seeds, n_robots=3), indent=2), encoding='utf-8')
    rows = []
    # Sequential seeds keep memory bounded and work on Windows as well as Linux.
    for seed in range(args.seeds):
        print(f'Training three CQ robots: seed {seed + 1}/{args.seeds}', flush=True)
        row = run_one(('warehouse3', 'cq', seed, params))
        rows.append(row)
        with (args.out / 'runs.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        table = summarise(rows, ['warehouse3'], ['cq'], args.max_steps, paper=False)
        (args.out / 'summary.txt').write_text(table + '\n', encoding='utf-8')
        print(f'Success={row["success_rate"]:.1%}; steps per robot: '
              f'{[row[f"steps_robot{i}"] for i in (1, 2, 3)]}', flush=True)
    print(table)
    print(f'Saved models in {args.out / "warehouse3"}')


if __name__ == '__main__':
    main()
