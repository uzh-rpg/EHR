import argparse
import re
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm


def parse_frame_name(filename: str) -> Tuple[int, int]:
    """
    Parse frame filename to extract frame index and intermediate index.
    
    Returns:
        (frame_idx, intermediate_idx) where intermediate_idx=0 for fit files
    """
    # Pattern for fit files: frame_XXX_fit_000_compare.jpg
    fit_pattern = r'frame_(\d+)_fit_\d+_compare\.(jpg|png)$'
    # Pattern for intermediate files: frame_XXX_intermediate_YYY_compare.jpg
    inter_pattern = r'frame_(\d+)_intermediate_(\d+)_compare\.(jpg|png)$'
    
    fit_match = re.match(fit_pattern, filename, re.IGNORECASE)
    if fit_match:
        return (int(fit_match.group(1)), 0)
    
    inter_match = re.match(inter_pattern, filename, re.IGNORECASE)
    if inter_match:
        return (int(inter_match.group(1)), int(inter_match.group(2)))
    
    return None


def collect_frames(input_dir: Path) -> List[Path]:
    """
    Collect and sort all comparison frames from input directory.
    
    Returns frames sorted by (frame_idx, intermediate_idx).
    """
    frames = []
    
    for ext in ['jpg', 'png', 'JPG', 'PNG']:
        frames.extend(input_dir.glob(f'*_compare.{ext}'))
    
    # Parse and sort frames
    parsed_frames = []
    for frame_path in frames:
        parsed = parse_frame_name(frame_path.name)
        if parsed is not None:
            parsed_frames.append((parsed, frame_path))
    
    # Sort by (frame_idx, intermediate_idx)
    parsed_frames.sort(key=lambda x: x[0])
    
    return [f[1] for f in parsed_frames]


def create_video(
    frame_paths: List[Path],
    output_path: Path,
    fps: float = 30.0,
    codec: str = 'mp4v'
) -> None:
    """
    Create a video from a list of frame image paths.
    
    Args:
        frame_paths: Ordered list of paths to frame images
        output_path: Path for output video file
        fps: Frames per second
        codec: Video codec (default: mp4v for .mp4)
    """
    if len(frame_paths) == 0:
        print("Error: No frames found!")
        return
    
    # Read first frame to get dimensions
    first_frame = cv2.imread(str(frame_paths[0]))
    if first_frame is None:
        print(f"Error: Could not read first frame: {frame_paths[0]}")
        return
    
    height, width = first_frame.shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    print(f"Creating video: {output_path}")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    print(f"  Total frames: {len(frame_paths)}")
    print(f"  Duration: {len(frame_paths) / fps:.2f} seconds")
    
    for frame_path in tqdm(frame_paths, desc="Writing frames"):
        frame = cv2.imread(str(frame_path))
        if frame is None:
            print(f"Warning: Could not read frame: {frame_path}")
            continue
        
        # Ensure same dimensions
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))
        
        out.write(frame)
    
    out.release()
    print(f"Video saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Convert video tracking intermediates into a fluid video.'
    )
    parser.add_argument(
        'input_dir',
        type=str,
        help='Directory containing the frame images'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Output video path (default: input_dir/tracking_video.mp4)'
    )
    parser.add_argument(
        '--fps',
        type=float,
        default=30.0,
        help='Frames per second (default: 30)'
    )
    parser.add_argument(
        '--codec',
        type=str,
        default='mp4v',
        help='Video codec (default: mp4v)'
    )
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"Error: Input directory does not exist: {input_dir}")
        return
    
    # Collect and sort frames
    frame_paths = collect_frames(input_dir)
    
    if len(frame_paths) == 0:
        print("Error: No matching frames found in the input directory.")
        print("Expected frame patterns:")
        print("  - frame_XXX_fit_000_compare.jpg")
        print("  - frame_XXX_intermediate_YYY_compare.jpg")
        return
    
    print(f"Found {len(frame_paths)} frames")
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_dir / 'tracking_video.mp4'
    
    # Create video
    create_video(frame_paths, output_path, fps=args.fps, codec=args.codec)


if __name__ == '__main__':
    main()
