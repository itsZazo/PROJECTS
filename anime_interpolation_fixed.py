#!/usr/bin/env python3
"""
Fixed Anime Video Frame Interpolation Script
Handles frame interpolation using AnimeInterp with proper error handling
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path


def debug(message):
    """Print debug messages"""
    print(f"[DEBUG] {message}")


def run_command(cmd, desc="Command", capture_output=True, cwd=None):
    """
    Run a command with proper error handling and output capture
    
    Args:
        cmd: Command to run (list or string)
        desc: Description of the command
        capture_output: Whether to capture stdout/stderr
        cwd: Working directory for the command
    
    Returns:
        CompletedProcess object
    """
    try:
        debug(f"Running command: {' '.join(cmd) if isinstance(cmd, list) else cmd}")
        
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=capture_output,
            text=True,
            cwd=cwd
        )
        
        debug(f"✅ {desc} completed successfully.")
        
        if capture_output and result.stdout:
            debug(f"Output: {result.stdout[:500]}")  # Show first 500 chars
            
        return result
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error during {desc}:")
        print(f"Exit code: {e.returncode}")
        
        if e.stdout:
            print(f"\nStdout:\n{e.stdout}")
        if e.stderr:
            print(f"\nStderr:\n{e.stderr}")
            
        raise Exception(f"{desc} failed with exit code {e.returncode}")
    
    except FileNotFoundError as e:
        print(f"\n❌ Command not found: {e}")
        print(f"Make sure the required tools are installed.")
        raise


def setup_animeinterp():
    """Download and setup AnimeInterp repository"""
    debug("📦 Starting AnimeInterp setup...")
    
    # Check if already exists
    if os.path.exists("AnimeInterp"):
        debug("✅ AnimeInterp directory already exists. Skipping clone.")
        return
    
    # Clone repository
    run_command(
        ["git", "clone", "https://github.com/lisiyao21/AnimeInterp.git"],
        "Repository clone"
    )
    
    debug("✅ Repository ready.")


def install_dependencies():
    """Install required Python packages"""
    debug("📚 Installing dependencies...")
    
    packages = [
        "torch",
        "torchvision", 
        "opencv-python",
        "scipy",
        "scikit-image",
        "tqdm",
        "cupy-cuda11x"  # Note: This may need adjustment based on CUDA version
    ]
    
    for package in packages:
        debug(f"Installing {package}...")
        try:
            run_command(
                [sys.executable, "-m", "pip", "install", package],
                f"Installing {package}",
                capture_output=False  # Show installation progress
            )
        except Exception as e:
            print(f"⚠️ Warning: Failed to install {package}: {e}")
            print("Continuing anyway...")
    
    debug("✅ All libraries installation attempted.")


def download_model():
    """Download pretrained model"""
    debug("🤖 Downloading pretrained model...")
    
    model_dir = Path("AnimeInterp/checkpoints")
    model_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = model_dir / "anime_interp_full.ckpt"
    
    if model_path.exists():
        debug("✅ Model already exists. Skipping download.")
        return
    
    # Download using wget or curl
    model_url = "https://www.dropbox.com/s/oc8juclx1775qib/anime_interp_full.ckpt?dl=1"
    
    try:
        run_command(
            ["wget", "-O", str(model_path), model_url],
            "Model download"
        )
    except:
        # Try with curl if wget fails
        debug("wget failed, trying curl...")
        run_command(
            ["curl", "-L", "-o", str(model_path), model_url],
            "Model download"
        )
    
    debug("✅ Model downloaded successfully.")


def extract_frames(video_path, output_dir="input_frames"):
    """Extract frames from video"""
    debug("🎬 Extracting frames from video...")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract frames using ffmpeg
    output_pattern = os.path.join(output_dir, "frame_%05d.png")
    
    run_command(
        [
            "ffmpeg", "-i", video_path,
            "-qscale:v", "2",
            output_pattern
        ],
        "Frame extraction",
        capture_output=True
    )
    
    # Count extracted frames
    frame_files = sorted([f for f in os.listdir(output_dir) if f.endswith('.png')])
    num_frames = len(frame_files)
    
    debug(f"✅ Extracted {num_frames} frames.")
    return num_frames


def interpolate_frames(input_dir="input_frames", output_dir="output_frames"):
    """Interpolate frames between consecutive frames"""
    debug("🚀 Starting frame interpolation...")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get sorted list of input frames
    frame_files = sorted([f for f in os.listdir(input_dir) if f.endswith('.png')])
    
    if len(frame_files) < 2:
        raise Exception("Need at least 2 frames for interpolation")
    
    # Interpolate between consecutive frames
    successful = 0
    failed = 0
    
    for i in range(len(frame_files) - 1):
        frame_before = os.path.join(input_dir, frame_files[i])
        frame_after = os.path.join(input_dir, frame_files[i + 1])
        output_frame = os.path.join(output_dir, f"interp_{i:05d}.png")
        
        debug(f"Interpolating between:")
        debug(f"  {frame_before}")
        debug(f"  {frame_after}")
        debug(f"  → {output_frame}")
        
        try:
            # Run interpolation
            run_command(
                [
                    sys.executable, "test.py",
                    "--model", "checkpoints/anime_interp_full.ckpt",
                    "--img_before", frame_before,
                    "--img_after", frame_after,
                    "--output", output_frame
                ],
                f"Frame pair {i+1}/{len(frame_files)-1}",
                capture_output=True,
                cwd="AnimeInterp"
            )
            successful += 1
            
        except Exception as e:
            print(f"\n❌ Failed to interpolate frame pair {i+1}: {e}\n")
            failed += 1
            # Continue with other frames instead of stopping
    
    debug(f"✅ Interpolation complete: {successful} successful, {failed} failed")
    return successful, failed


def create_output_video(input_dir="output_frames", output_video="interpolated_output.mp4", fps=30):
    """Create video from interpolated frames"""
    debug("🎥 Creating output video...")
    
    # Check if there are any frames
    frames = sorted([f for f in os.listdir(input_dir) if f.endswith('.png')])
    
    if not frames:
        raise Exception("No interpolated frames found!")
    
    debug(f"Found {len(frames)} interpolated frames")
    
    # Create video using ffmpeg
    input_pattern = os.path.join(input_dir, "interp_%05d.png")
    
    run_command(
        [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", input_pattern,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            output_video
        ],
        "Video creation",
        capture_output=True
    )
    
    debug(f"✅ Output video created: {output_video}")
    return output_video


def main():
    """Main execution function"""
    print("=" * 60)
    print("ANIME VIDEO FRAME INTERPOLATION")
    print("=" * 60)
    
    try:
        # Step 1: Setup
        setup_animeinterp()
        
        # Step 2: Install dependencies (optional, comment out if already installed)
        # install_dependencies()
        
        # Step 3: Download model
        download_model()
        
        # Step 4: Get video path
        print("\n📹 Please provide your anime video file path:")
        video_path = input("> ").strip()
        
        # Handle paths with spaces and quotes
        video_path = video_path.strip('"').strip("'")
        
        if not os.path.exists(video_path):
            print(f"❌ Video file not found: {video_path}")
            return
        
        debug(f"✅ Found video file: {video_path}")
        
        # Step 5: Extract frames
        num_frames = extract_frames(video_path)
        
        # Step 6: Interpolate frames
        successful, failed = interpolate_frames()
        
        if successful == 0:
            print("\n❌ No frames were successfully interpolated!")
            print("Please check the error messages above.")
            return
        
        # Step 7: Create output video
        output_video = create_output_video()
        
        print("\n" + "=" * 60)
        print("✅ PROCESSING COMPLETE!")
        print(f"Output video: {output_video}")
        print(f"Original frames: {num_frames}")
        print(f"Interpolated frames: {successful}")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Process interrupted by user.")
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
