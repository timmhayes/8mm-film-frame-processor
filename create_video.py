"""
Video creation utility for YOLO-processed 8mm film frames.
Creates a video file from the aligned and cropped frames using config paths.
"""

import cv2
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
from utils import load_config

def create_video_from_frames(input_dir: str, output_video: str, fps: float = 18.0, 
                           frame_pattern: str = "frame_*.png"):
    """
    Create a video file from YOLO-processed frames.
    
    Args:
        input_dir: Directory containing processed frames
        output_video: Output video file path
        fps: Frames per second (8mm film is typically 18 fps)
        frame_pattern: Glob pattern for frame files
    """
    input_path = Path(input_dir)
    
    # Get all frame files and sort them numerically
    # Filter out detection/visualization files and get only main processed frames
    all_files = list(input_path.glob(frame_pattern))
    frame_files = [f for f in all_files if 'detection' not in f.name and 'improved' not in f.name]
    frame_files = sorted(frame_files, key=lambda x: int(x.stem.split('_')[-1]))
    
    if not frame_files:
        print(f"No frames found in {input_dir} with pattern {frame_pattern}")
        return False
    
    print(f"Found {len(frame_files)} frames")
    
    # Read first frame to get dimensions
    first_frame = cv2.imread(str(frame_files[0]))
    if first_frame is None:
        print(f"Could not read first frame: {frame_files[0]}")
        return False
    
    height, width = first_frame.shape[:2]
    print(f"Frame dimensions: {width}x{height}")
    print(f"Output FPS: {fps}")
    
    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # or use 'XVID'
    video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    if not video_writer.isOpened():
        print("Error: Could not open video writer")
        return False
    
    # Process all frames
    for frame_file in tqdm(frame_files, desc="Creating video"):
        frame = cv2.imread(str(frame_file))
        if frame is not None:
            # Ensure frame matches target dimensions
            current_height, current_width = frame.shape[:2]
            if current_width != width or current_height != height:
                frame = cv2.resize(frame, (width, height))
            
            video_writer.write(frame)
        else:
            print(f"Warning: Could not read frame {frame_file}")
    
    # Release everything
    video_writer.release()
    
    print(f"Video created successfully: {output_video}")
    
    # Calculate video duration
    duration_seconds = len(frame_files) / fps
    duration_minutes = duration_seconds / 60
    print(f"Video duration: {duration_minutes:.1f} minutes ({duration_seconds:.1f} seconds)")
    
    return True

def create_comparison_video(original_dir: str, processed_dir: str, output_video: str, 
                          fps: float = 18.0):
    """
    Create a side-by-side comparison video showing original vs YOLO-processed frames.
    
    Args:
        original_dir: Directory with original frames
        processed_dir: Directory with YOLO-processed frames
        output_video: Output video file path
        fps: Frames per second
    """
    orig_path = Path(original_dir)
    proc_path = Path(processed_dir)
    
    # Get original frames with frame_*.png pattern
    all_orig_files = list(orig_path.glob("frame_*.png"))
    orig_files = [f for f in all_orig_files if 'detection' not in f.name and 'improved' not in f.name]
    orig_files = sorted(orig_files, key=lambda x: int(x.stem.split('_')[-1]))
    
    # Get processed frames with frame_*.png pattern (YOLO output)
    all_proc_files = list(proc_path.glob("frame_*.png"))
    proc_files = [f for f in all_proc_files if 'detection' not in f.name and 'improved' not in f.name]
    proc_files = sorted(proc_files, key=lambda x: int(x.stem.split('_')[-1]))
    
    if len(orig_files) != len(proc_files):
        print(f"Warning: Different number of original ({len(orig_files)}) and processed ({len(proc_files)}) frames")
    
    min_frames = min(len(orig_files), len(proc_files))
    print(f"Creating comparison video with {min_frames} frames")
    
    if min_frames == 0:
        print("Error: No matching frames found for comparison")
        return False
    
    # Read sample frames to determine output size
    orig_sample = cv2.imread(str(orig_files[0]))
    proc_sample = cv2.imread(str(proc_files[0]))
    
    if orig_sample is None or proc_sample is None:
        print("Error: Could not read sample frames")
        return False
    
    # Resize original to match processed height for side-by-side comparison
    proc_height, proc_width = proc_sample.shape[:2]
    orig_height, orig_width = orig_sample.shape[:2]
    
    # Calculate resize dimensions to maintain aspect ratio
    scale = proc_height / orig_height
    new_orig_width = int(orig_width * scale)
    
    # Total output width
    output_width = new_orig_width + proc_width
    output_height = proc_height
    
    print(f"Comparison video dimensions: {output_width}x{output_height}")
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_video, fourcc, fps, (output_width, output_height))
    
    if not video_writer.isOpened():
        print("Error: Could not open video writer")
        return False
    
    # Create comparison frames
    for i in tqdm(range(min_frames), desc="Creating comparison video"):
        orig_frame = cv2.imread(str(orig_files[i]))
        proc_frame = cv2.imread(str(proc_files[i]))
        
        if orig_frame is None or proc_frame is None:
            continue
        
        # Get current processed frame dimensions
        current_proc_height, current_proc_width = proc_frame.shape[:2]
        
        # Resize processed frame to match target dimensions if necessary
        if current_proc_width != proc_width or current_proc_height != proc_height:
            proc_frame = cv2.resize(proc_frame, (proc_width, proc_height))
        
        # Resize original frame
        orig_resized = cv2.resize(orig_frame, (new_orig_width, proc_height))
        
        # Create side-by-side frame
        comparison_frame = np.hstack([orig_resized, proc_frame])
        
        # Ensure comparison frame has exact target dimensions
        current_comp_height, current_comp_width = comparison_frame.shape[:2]
        if current_comp_width != output_width or current_comp_height != output_height:
            comparison_frame = cv2.resize(comparison_frame, (output_width, output_height))
        
        # Add labels
        cv2.putText(comparison_frame, "Original", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(comparison_frame, "YOLO Processed", (new_orig_width + 10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        video_writer.write(comparison_frame)
    
    video_writer.release()
    print(f"Comparison video created: {output_video}")
    return True

def main():
    """Main function to create videos from YOLO-processed frames using config paths."""
    print("YOLO 8mm Film Video Creator")
    print("=" * 35)
    
    # Load configuration
    config = load_config()
    
    # Get paths from config
    paths = config.get("paths", {})
    input_dir = paths.get("input_directory", "Input")
    output_dir = paths.get("output_directory", "Output")
    
    # Get video output filenames from config
    video_config = config.get("video_output", {})
    main_video_name = video_config.get("main_video", "8mm_yolo_processed.mp4")
    comparison_video_name = video_config.get("comparison_video", "8mm_yolo_comparison.mp4")
    
    print(f"Using paths from config:")
    print(f"  Input: {input_dir}")
    print(f"  Output: {output_dir}")
    print(f"Video output files:")
    print(f"  Main video: {main_video_name}")
    print(f"  Comparison video: {comparison_video_name}")
    
    # Create main video from YOLO-processed frames
    print(f"\n1. Creating main video from YOLO-processed frames in {output_dir}...")
    success = create_video_from_frames(
        input_dir=output_dir,
        output_video=main_video_name,
        fps=18.0,  # Standard 8mm film frame rate
        frame_pattern="frame_*.png"  # YOLO output pattern
    )
    
    if success:
        print("[OK] Main YOLO-processed video created successfully!")
    else:
        print("[FAIL] Failed to create main video")
    
    # Create comparison video
    print(f"\n2. Creating comparison video (original vs YOLO-processed)...")
    # comparison_success = create_comparison_video(
    #     original_dir=input_dir,
    #     processed_dir=output_dir, 
    #     output_video=comparison_video_name,
    #     fps=18.0
    # )
    
    # if comparison_success:
    #     print("[OK] Comparison video created successfully!")
    # else:
    #     print("[FAIL] Failed to create comparison video")
    
    print("\n" + "=" * 50)
    print("YOLO Video creation complete!")
    print("\nOutput files:")
    if success:
        print(f"- {main_video_name}: Your final YOLO-processed movie")
    # if comparison_success:
    #     print(f"- {comparison_video_name}: Side-by-side comparison (original vs YOLO)")
    
    # total_success = success or comparison_success
    # if total_success:
    #     print("\nYou can now play these videos to see the results of YOLO frame processing.")
    # else:
    #     print("\nNo videos were created successfully. Check your frame directories and config.")

if __name__ == "__main__":
    main()