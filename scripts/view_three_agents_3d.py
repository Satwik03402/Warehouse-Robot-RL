"""Open a PyBullet GUI and record a three-robot learned replay to MP4.

    python -m scripts.view_three_agents_3d outputs/three_agents_job_2685412_0
    python -m scripts.view_three_agents_3d outputs/three_agents_job_2685412_0 --seed 3 --close

Run on a graphical desktop, not a plain SSH/batch session. Dependencies:
    python -m pip install numpy pybullet pillow imageio-ffmpeg

The mouse-controlled GUI camera is also used for recording. Recording ends after
the rollout and a two-second final hold; the window stays open unless --close.
Ctrl+C or closing the window during playback finalizes a partial recording.
Motion is interpolated from the saved policy, not computed by physics or A*.
"""
import argparse
import math
from pathlib import Path
import subprocess
import time

import imageio_ffmpeg
import numpy as np
import pybullet as p
from PIL import Image, ImageDraw

from marl.arena import MultiRobotEnv
from marl.grid import Grid
from marl.replay import load_run, rollout
from scripts import render3d as scene


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return result


def place_robots(grid, robots, current, following, fraction):
    """Interpolate a simultaneous move; hide robots only after their arrival frame."""
    collided = {c[0] for c in following['conflicts']}
    collided.update(c[1] for c in following['conflicts'] if c[2] != 'occupied')
    ease = fraction * fraction * (3 - 2 * fraction)
    for k, robot in enumerate(robots):
        x0, y0 = grid.cell(int(current['pos'][k]))
        x1, y1 = grid.cell(int(following['pos'][k]))
        yaw = math.atan2(y1 - y0, x1 - x0) if (x0, y0) != (x1, y1) else 0.0
        robot.place(x0 + (x1 - x0) * ease + 0.5,
                    y0 + (y1 - y0) * ease + 0.5, yaw,
                    current['coord'][k], k in collided,
                    visible=not current['done'][k])


def capture(client, width, height, frame, seed, grid=None):
    if grid is None:
        camera = p.getDebugVisualizerCamera(physicsClientId=client)
        view = camera[2]
        projection = list(camera[3])
        # Keep the GUI camera's vertical field of view at the recording aspect ratio.
        projection[0] = projection[5] / (width / height)
        renderer = p.ER_BULLET_HARDWARE_OPENGL
    else:
        view = p.computeViewMatrixFromYawPitchRoll(
            (grid.width / 2, grid.height / 2, 0), 19, 35, -60, 0, 2)
        projection = p.computeProjectionMatrixFOV(48, width / height, 0.1, 100)
        renderer = p.ER_TINY_RENDERER
    _, _, rgba, _, _ = p.getCameraImage(
        width, height, viewMatrix=view, projectionMatrix=projection,
        renderer=renderer, physicsClientId=client)
    pixels = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 68), fill='#fafaf8')
    draw.text((16, 8), f'CQ-learning | Three robots | Seed {seed} | Step {frame["t"]}',
              fill='#171717', font=scene.font(22))
    draw.text((16, 39), 'Green halo: coordination | Red halo: collision | Colored tile: goal',
              fill='#555555', font=scene.font(16))
    draw.rectangle((0, height - 42, width, height), fill='#fafaf8')
    for k, color in enumerate(('#2a78d6', '#eb6834', '#9755cc')):
        status = 'arrived' if frame['done'][k] else ('coordinating' if frame['coord'][k] else 'moving')
        draw.text((16 + k * width // 3, height - 31), f'Robot {k + 1}: {status}',
                  fill=color, font=scene.font(18))
    return image.tobytes()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--replay-seed', type=int, default=10_000)
    parser.add_argument('--max-steps', type=positive_int)
    parser.add_argument('--fps', type=positive_int, default=30)
    parser.add_argument('--frames-per-step', type=positive_int, default=12)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--close', action='store_true', help='close the GUI after recording')
    parser.add_argument('--headless', action='store_true', help='record on a batch node without a window')
    args = parser.parse_args(argv)
    model = args.run / 'warehouse3' / f'cq_seed{args.seed}.npz'
    if not model.is_file():
        parser.error(f'missing model: {model}')
    out = args.out or args.run / 'videos' / f'cq_three_agents_3d_seed{args.seed}.mp4'
    if out.suffix.lower() != '.mp4' or out.exists():
        parser.error('--out must be a new .mp4 file')
    policies, meta = load_run(model)
    grid = Grid.load(meta['map'])
    if len(policies) != 3 or len(grid.agents) != 3:
        parser.error('expected three robots in the model and map')
    env = MultiRobotEnv(grid, p_fail=meta['p_fail'], seed=args.replay_seed,
                        max_steps=args.max_steps or meta['max_steps'])
    frames = rollout(env, policies)
    encoder = imageio_ffmpeg.get_ffmpeg_exe()
    client = p.connect(p.DIRECT if args.headless else p.GUI)
    if client < 0:
        raise RuntimeError('Cannot open PyBullet. Run from a graphical desktop session.')
    process = None
    old_palette = scene.ROBOT_RGB
    written, interrupted = 0, False
    try:
        # Reuse the existing detailed warehouse assets with a third robot color.
        scene.ROBOT_RGB = [*old_palette[:2], (0.59, 0.33, 0.80)]
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
        p.resetDebugVisualizerCamera(19, 35, -60,
                                     (grid.width / 2, grid.height / 2, 0), physicsClientId=client)
        scene.build_scene(grid, env.goals, client)
        robots = [scene.Robot(k, client) for k in range(3)]
        width, height = 1280, 720
        out.parent.mkdir(parents=True, exist_ok=True)
        process = subprocess.Popen(
            [encoder, '-n', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
             '-s', f'{width}x{height}', '-r', str(args.fps), '-i', '-', '-an',
             '-c:v', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p',
             '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
        print('Recording headless 3D video.' if args.headless else
              'Recording. You can orbit the camera with the mouse; Ctrl+C stops playback.', flush=True)
        try:
            for index, current in enumerate(frames):
                following = frames[min(index + 1, len(frames) - 1)]
                count = args.frames_per_step if index < len(frames) - 1 else 2 * args.fps
                for subframe in range(count):
                    if not p.isConnected(client):
                        interrupted = True
                        break
                    started = time.perf_counter()
                    fraction = subframe / max(1, count - 1)
                    place_robots(grid, robots, current, following, fraction)
                    p.stepSimulation(physicsClientId=client)
                    process.stdin.write(capture(client, width, height, current, args.seed,
                                                grid if args.headless else None))
                    written += 1
                    if not args.headless:
                        time.sleep(max(0, 1 / args.fps - (time.perf_counter() - started)))
                if interrupted:
                    break
        except KeyboardInterrupt:
            interrupted = True
        except p.error:
            if p.isConnected(client):
                raise
            interrupted = True
        finally:
            process.stdin.close()
            result = process.wait()
        if result != 0 or written == 0:
            raise RuntimeError('Video encoder failed or no frames were recorded; check the error output.')
        print(f'Saved {out} ({written / args.fps:.1f} seconds'
              + (', partial replay)' if interrupted else ')'), flush=True)
        if not args.headless and not args.close and not interrupted:
            print('Recording finished. Close the PyBullet window or press Ctrl+C to exit.', flush=True)
            try:
                while p.isConnected(client):
                    time.sleep(0.1)
            except KeyboardInterrupt:
                pass
    finally:
        scene.ROBOT_RGB = old_palette
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        if p.isConnected(client):
            p.disconnect(client)


if __name__ == '__main__':
    main()
