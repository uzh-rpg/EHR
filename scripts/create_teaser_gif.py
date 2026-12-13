#!/usr/bin/env python3
"""
Create a teaser GIF from rendered mesh frames.

Usage:
    python create_teaser_gif.py --data-dir /home/samuel/data/FINAL/4
"""

import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm


def create_teaser_gif(data_dir, output_path, start_frame=0, end_frame=None,
                      step=1, fps=30, loop_mode='forward'):
    """Create a GIF from the rendered mesh frames."""

    data_dir = Path(data_dir)
    imgs_dir = data_dir / 'output' / 'imgs'

    # Find all frames
    all_frames = sorted(imgs_dir.glob('*.jpg'))
    total_frames = len(all_frames)

    if total_frames == 0:
        print(f"ERROR: No .jpg files found in {imgs_dir}")
        return None

    if end_frame is None:
        end_frame = total_frames

    end_frame = min(end_frame, total_frames)

    print(f"Creating teaser GIF from frames {start_frame} to {end_frame} (step={step})")
    print(f"Total frames available: {total_frames}")

    # Load frames
    frames = []
    frame_paths = all_frames[start_frame:end_frame:step]

    for path in tqdm(frame_paths, desc="Loading frames"):
        img = Image.open(path).convert('RGB')
        frames.append(img)

    if not frames:
        print("ERROR: No frames loaded")
        return None

    # Handle loop mode
    if loop_mode == 'boomerang':
        # Add reversed frames for smooth back-and-forth
        frames = frames + frames[-2:0:-1]
    elif loop_mode == 'reverse':
        frames = frames[::-1]

    # Calculate duration per frame (in ms)
    duration = int(1000 / fps)

    # Save GIF
    print(f"Saving GIF to {output_path}...")
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0  # Infinite loop
    )

    print(f"Done! GIF saved with {len(frames)} frames at {fps} fps")
    print(f"Resolution: {frames[0].width} x {frames[0].height}")

    return output_path


def main():
    parser = argparse.ArgumentParser(description='Create teaser GIF from mesh renders')
    parser.add_argument('--data-dir', type=str, default='/home/samuel/data/FINAL/4',
                        help='Path to subject data directory')
    parser.add_argument('--output', type=str, default=None,
                        help='Output GIF path (default: data_dir/teaser.gif)')
    parser.add_argument('--start', type=int, default=0,
                        help='Start frame index')
    parser.add_argument('--end', type=int, default=None,
                        help='End frame index (default: all frames)')
    parser.add_argument('--step', type=int, default=1,
                        help='Frame step (default: 1)')
    parser.add_argument('--fps', type=int, default=30,
                        help='Output GIF frame rate')
    parser.add_argument('--loop', choices=['forward', 'boomerang', 'reverse'],
                        default='forward', help='Loop mode')

    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    if args.output is None:
        output_path = data_dir / 'teaser.gif'
    else:
        output_path = Path(args.output)

    create_teaser_gif(
        data_dir=data_dir,
        output_path=output_path,
        start_frame=args.start,
        end_frame=args.end,
        step=args.step,
        fps=args.fps,
        loop_mode=args.loop
    )


if __name__ == '__main__':
    main()
