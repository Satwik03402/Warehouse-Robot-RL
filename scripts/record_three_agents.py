"""Record a headless 2D MP4 of three saved robot policies, without retraining.

python -m scripts.record_three_agents outputs/three_agents_job_2685412_0

Requires Pillow and imageio-ffmpeg in addition to the training dependencies.
The video shows actual greedy rollout states, with each step held for readability.
Green rings indicate the policy used for the next action; red rings mark robots
penalized for a collision on the preceding transition. Finished robots disappear.
"""
import argparse
from pathlib import Path
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from marl.arena import MultiRobotEnv
from marl.grid import Grid
from marl.replay import load_run, rollout
from scripts.train_three_agents import positive_int


COLORS = ['#2a78d6', '#eb6834', '#9755cc']


def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default(size=size)


def draw_frame(grid, frames, index, seed):
    cell, left, top = 48, 24, 100
    width = max(816, grid.width * cell + 2 * left)
    height = top + grid.height * cell + 124
    image = Image.new('RGB', (width + width % 2, height + height % 2), '#fafaf8')
    draw = ImageDraw.Draw(image)
    frame = frames[index]

    def center(state):
        x, y = grid.cell(int(state))
        return left + (x + 0.5) * cell, top + (grid.height - y - 0.5) * cell

    draw.text((left, 14), 'CQ-learning | Three warehouse robots', fill='#171717', font=font(24))
    draw.text((left, 48), f'Seed {seed} | Step {frame["t"]} | Greedy learned policy',
              fill='#555555', font=font(17))
    draw.text((left, 74), 'Green ring: coordination   Red ring: collision   Square: goal',
              fill='#555555', font=font(15))
    free = set(grid.free)
    for y in range(grid.height):
        for x in range(grid.width):
            x0, y0 = left + x * cell, top + (grid.height - y - 1) * cell
            draw.rectangle((x0, y0, x0 + cell, y0 + cell),
                           fill='white' if (x, y) in free else '#41454b', outline='#ddddda')
    for a, b in grid.walls:
        (x1, y1), (x2, y2) = sorted((a, b))
        if x1 == x2:
            x0, y0 = left + x1 * cell, top + (grid.height - y2) * cell
            draw.line((x0, y0, x0 + cell, y0), fill='#222222', width=5)
        else:
            x0, y0 = left + x2 * cell, top + (grid.height - y1 - 1) * cell
            draw.line((x0, y0, x0, y0 + cell), fill='#222222', width=5)
    collided = {c[0] for c in frame['conflicts']}
    collided.update(c[1] for c in frame['conflicts'] if c[2] != 'occupied')
    for k, (_, goal) in enumerate(grid.agents):
        color = COLORS[k]
        gx, gy = center(grid.idx(goal))
        draw.rectangle((gx - 20, gy - 20, gx + 20, gy + 20), outline=color, width=3)
        trail = [center(f['pos'][k]) for f in frames[:index + 1]]
        if len(trail) > 1:
            draw.line(trail, fill=color, width=3)
        if not frame['done'][k]:
            cx, cy = center(frame['pos'][k])
            if frame['coord'][k]:
                draw.ellipse((cx - 21, cy - 21, cx + 21, cy + 21), outline='#1baf7a', width=3)
            if k in collided:
                draw.ellipse((cx - 23, cy - 23, cx + 23, cy + 23), outline='#e34948', width=3)
            draw.ellipse((cx - 16, cy - 16, cx + 16, cy + 16), fill=color)
            draw.text((cx, cy), str(k + 1), fill='white', font=font(18), anchor='mm')
        arrival = next((f['t'] for f in frames[:index + 1] if f['done'][k]), None)
        status = f'arrived at step {arrival}' if arrival is not None else 'moving'
        draw.text((left, top + grid.height * cell + 10 + k * 25),
                  f'Robot {k + 1}: {status}', fill=color, font=font(17))
    if index == len(frames) - 1:
        status = 'All robots arrived' if frame['done'].all() else 'Step limit reached'
        draw.text((left, height - 30), status, fill='#171717', font=font(18))
    return image


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path, help='directory containing warehouse3/cq_seedN.npz')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--replay-seed', type=int, default=10_000)
    parser.add_argument('--fps', type=positive_int, default=20)
    parser.add_argument('--frames-per-step', type=positive_int, default=8)
    parser.add_argument('--max-steps', type=positive_int)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    policies, meta = load_run(args.run / 'warehouse3' / f'cq_seed{args.seed}.npz')
    grid = Grid.load(meta['map'])
    if len(policies) != 3 or len(grid.agents) != 3:
        parser.error('this renderer requires three robots')
    env = MultiRobotEnv(grid, p_fail=meta['p_fail'], seed=args.replay_seed,
                        max_steps=args.max_steps or meta['max_steps'])
    frames = rollout(env, policies)
    out = args.out or args.run / 'videos' / f'cq_three_agents_seed{args.seed}.mp4'
    if out.suffix.lower() != '.mp4':
        parser.error('--out must have an .mp4 extension')
    if out.exists():
        parser.error(f'output already exists: {out}; choose a different --out')
    out.parent.mkdir(parents=True, exist_ok=True)
    first = draw_frame(grid, frames, 0, args.seed)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-n', '-loglevel', 'error',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{first.width}x{first.height}',
               '-r', str(args.fps), '-i', '-', '-an', '-c:v', 'libx264',
               '-threads', '1', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for index in range(len(frames)):
            image = first if index == 0 else draw_frame(grid, frames, index, args.seed)
            repeats = args.frames_per_step
            if index == len(frames) - 1:
                repeats += 2 * args.fps
            pixels = image.tobytes()
            for _ in range(repeats):
                process.stdin.write(pixels)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError('FFmpeg failed; see its error output above')
    except BaseException:
        if process.poll() is None:
            process.kill()
        process.wait()
        raise
    arrivals = [next((f['t'] for f in frames if f['done'][k]), None) for k in range(3)]
    print(f'Saved {out}; arrival steps={arrivals}; success={bool(frames[-1]["done"].all())}')


if __name__ == '__main__':
    main()
