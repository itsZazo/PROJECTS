#!/usr/bin/env python3
"""
Anime Video Frame Interpolation - Jupyter/Colab Version
Fixed version with proper error handling for notebook environments
"""

import os
import subprocess
import shutil
from pathlib import Path


def debug(message):
    """Print debug messages"""
    print(f"[DEBUG] {message}")


def run_command(cmd, desc="Command", capture_output=True, cwd=None, show_output=False):
    """
    Run a command with proper error handling and output capture
    Works better in Jupyter/Colab environments
    
    Args:
        cmd: Command to run (list or string)
        desc: Description of the command
        capture_output: Whether to capture stdout/stderr
        cwd: Working directory for the command
        show_output: Whether to print output immediately
    
    Returns:
        CompletedProcess object or raises exception
    """
    try:
        debug(f"Running command: {' '.join(cmd) if isinstance(cmd, list) else cmd}")
        
        if show_output:
            # For commands where we want to see output in real-time
            result = subprocess.run(
                cmd,
                check=True,
                cwd=cwd,
                text=True
            )
        else:
            # Capture output for later inspection
            result = subprocess.run(
                cmd,
                check=True,
                capture_output=capture_output,
                text=True,
                cwd=cwd
            )
        
        debug(f"✅ {desc} completed successfully.")
        
        if capture_output and hasattr(result, 'stdout') and result.stdout:
            output_preview = result.stdout[:300]
            if len(result.stdout) > 300:
                output_preview += "..."
            debug(f"Output preview: {output_preview}")
            
        return result
        
    except subprocess.CalledProcessError as e:
        error_msg = f"\n❌ Error during {desc}:\n"
        error_msg += f"Exit code: {e.returncode}\n"
        error_msg += f"Command: {' '.join(cmd) if isinstance(cmd, list) else cmd}\n"
        
        if hasattr(e, 'stdout') and e.stdout:
            error_msg += f"\nStdout:\n{e.stdout}\n"
        if hasattr(e, 'stderr') and e.stderr:
            error_msg += f"\nStderr:\n{e.stderr}\n"
        
        print(error_msg)
        raise Exception(f"{desc} failed. See error details above.")
    
    except FileNotFoundError as e:
        error_msg = f"\n❌ Command not found: {cmd[0] if isinstance(cmd, list) else cmd}\n"
        error_msg += "Make sure the required tool is installed.\n"
        print(error_msg)
        raise Exception(error_msg)
    
    except Exception as e:
        print(f"\n❌ Unexpected error during {desc}: {e}")
        raise


# ============================================================================
# SETUP FUNCTIONS
# ============================================================================

def setup_animeinterp():
    """Download and setup AnimeInterp repository"""
    debug("📦 Starting AnimeInterp setup...")
    
    if os.path.exists("AnimeInterp"):
        debug("✅ AnimeInterp directory already exists. Skipping clone.")
        return
    
    run_command(
        ["git", "clone", "https://github.com/lisiyao21/AnimeInterp.git"],
        "Repository clone",
        show_output=True
    )
    
    debug("✅ Repository ready.")


def install_dependencies():
    """Install required Python packages"""
    debug("📚 Installing dependencies...")
    
    packages = [
        ("torch", "torch"),
        ("torchvision", "torchvision"), 
        ("opencv-python", "opencv-python"),
        ("scipy", "scipy"),
        ("scikit-image", "scikit-image"),
        ("tqdm", "tqdm"),
    ]
    
    # Try to detect CUDA version for cupy
    try:
        result = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
        if "11." in result.stdout:
            packages.append(("cupy-cuda11x", "cupy-cuda11x"))
        elif "12." in result.stdout:
            packages.append(("cupy-cuda12x", "cupy-cuda12x"))
        else:
            debug("⚠️ CUDA version not detected, skipping cupy")
    except:
        debug("⚠️ nvcc not found, skipping cupy (GPU acceleration may not work)")
    
    for display_name, package_name in packages:
        debug(f"Installing {display_name}...")
        try:
            run_command(
                ["pip", "install", "-q", package_name],
                f"Installing {display_name}",
                show_output=False
            )
        except Exception as e:
            print(f"⚠️ Warning: Failed to install {display_name}")
            print("Continuing anyway...")
    
    debug("✅ All libraries installation attempted.")


def download_model():
    """Download pretrained model"""
    debug("🤖 Downloading pretrained model...")
    
    model_dir = Path("AnimeInterp/checkpoints")
    model_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = model_dir / "anime_interp_full.ckpt"
    
    if model_path.exists():
        file_size = model_path.stat().st_size / (1024 * 1024)  # MB
        if file_size > 10:  # Model should be larger than 10MB
            debug(f"✅ Model already exists ({file_size:.1f} MB). Skipping download.")
            return
        else:
            debug("⚠️ Model file seems incomplete, re-downloading...")
            model_path.unlink()
    
    # Download using wget (preferred) or curl
    model_url = "https://www.dropbox.com/s/oc8juclx1775qib/anime_interp_full.ckpt?dl=1"
    
    try:
        debug("Attempting download with wget...")
        run_command(
            ["wget", "-O", str(model_path), model_url],
            "Model download",
            show_output=True
        )
    except:
        try:
            debug("wget failed, trying curl...")
            run_command(
                ["curl", "-L", "-o", str(model_path), model_url],
                "Model download",
                show_output=True
            )
        except:
            debug("curl failed, trying gdown (for Google Drive/Dropbox)...")
            try:
                run_command(["pip", "install", "-q", "gdown"], "Installing gdown")
                run_command(
                    ["gdown", model_url, "-O", str(model_path)],
                    "Model download",
                    show_output=True
                )
            except Exception as e:
                raise Exception(f"Failed to download model with all methods: {e}")
    
    # Verify download
    if model_path.exists():
        file_size = model_path.stat().st_size / (1024 * 1024)
        debug(f"✅ Model downloaded successfully ({file_size:.1f} MB).")
    else:
        raise Exception("Model download failed - file not found after download")


def extract_frames(video_path, output_dir="input_frames"):
    """Extract frames from video"""
    debug("🎬 Extracting frames from video...")
    
    # Clean and recreate output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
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
    
    if num_frames < 2:
        raise Exception(f"Only extracted {num_frames} frame(s). Need at least 2 frames for interpolation.")
    
    debug(f"✅ Extracted {num_frames} frames.")
    return num_frames


def interpolate_frames(input_dir="input_frames", output_dir="output_frames"):
    """Interpolate frames between consecutive frames"""
    debug("🚀 Starting frame interpolation...")
    
    # Clean and recreate output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Get sorted list of input frames
    frame_files = sorted([f for f in os.listdir(input_dir) if f.endswith('.png')])
    
    if len(frame_files) < 2:
        raise Exception("Need at least 2 frames for interpolation")
    
    debug(f"Will create {len(frame_files) - 1} interpolated frames")
    
    # Interpolate between consecutive frames
    successful = 0
    failed = 0
    errors = []
    
    for i in range(len(frame_files) - 1):
        frame_before = os.path.join(input_dir, frame_files[i])
        frame_after = os.path.join(input_dir, frame_files[i + 1])
        output_frame = os.path.join(output_dir, f"interp_{i:05d}.png")
        
        progress = f"[{i+1}/{len(frame_files)-1}]"
        debug(f"{progress} Interpolating: {frame_files[i]} + {frame_files[i+1]} → interp_{i:05d}.png")
        
        try:
            # Run interpolation - use absolute paths for reliability
            abs_frame_before = os.path.abspath(frame_before)
            abs_frame_after = os.path.abspath(frame_after)
            abs_output_frame = os.path.abspath(output_frame)
            
            run_command(
                [
                    "python3", "test.py",
                    "--model", "checkpoints/anime_interp_full.ckpt",
                    "--img_before", abs_frame_before,
                    "--img_after", abs_frame_after,
                    "--output", abs_output_frame
                ],
                f"Interpolation {progress}",
                capture_output=True,
                cwd="AnimeInterp"
            )
            
            # Verify output was created
            if os.path.exists(output_frame):
                successful += 1
                debug(f"{progress} ✅ Success")
            else:
                failed += 1
                error_msg = f"{progress} Output file not created"
                errors.append(error_msg)
                debug(f"{progress} ❌ {error_msg}")
            
        except Exception as e:
            failed += 1
            error_msg = f"{progress} {str(e)[:100]}"
            errors.append(error_msg)
            print(f"❌ {error_msg}")
            # Continue with other frames instead of stopping
    
    print(f"\n{'='*60}")
    print(f"Interpolation Summary:")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Total: {len(frame_files)-1}")
    print(f"{'='*60}\n")
    
    if errors and len(errors) <= 5:
        print("Errors encountered:")
        for error in errors:
            print(f"  - {error}")
    
    if successful == 0:
        raise Exception("No frames were successfully interpolated!")
    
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
    
    # Remove output video if it exists
    if os.path.exists(output_video):
        os.remove(output_video)
    
    run_command(
        [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", input_pattern,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "medium",
            "-crf", "18",
            output_video
        ],
        "Video creation",
        capture_output=True
    )
    
    if os.path.exists(output_video):
        file_size = os.path.getsize(output_video) / (1024 * 1024)
        debug(f"✅ Output video created: {output_video} ({file_size:.1f} MB)")
    else:
        raise Exception("Video creation failed - output file not found")
    
    return output_video


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def run_interpolation(video_path, fps=30):
    """
    Main function to run the entire interpolation pipeline
    
    Args:
        video_path: Path to input video file
        fps: Frames per second for output video
    
    Returns:
        Path to output video
    """
    print("=" * 70)
    print("           ANIME VIDEO FRAME INTERPOLATION")
    print("=" * 70)
    
    try:
        # Validate video path
        video_path = video_path.strip('"').strip("'")
        
        if not os.path.exists(video_path):
            raise Exception(f"Video file not found: {video_path}")
        
        debug(f"✅ Found video file: {video_path}")
        
        # Run pipeline
        num_frames = extract_frames(video_path)
        successful, failed = interpolate_frames()
        output_video = create_output_video(fps=fps)
        
        # Summary
        print("\n" + "=" * 70)
        print("✅ PROCESSING COMPLETE!")
        print("=" * 70)
        print(f"📁 Output video: {output_video}")
        print(f"📊 Statistics:")
        print(f"   - Original frames: {num_frames}")
        print(f"   - Interpolated frames: {successful}")
        print(f"   - Failed interpolations: {failed}")
        print(f"   - Frame rate: {fps} fps")
        print("=" * 70)
        
        return output_video
        
    except Exception as e:
        print(f"\n{'='*70}")
        print("❌ PROCESSING FAILED")
        print(f"{'='*70}")
        print(f"Error: {e}")
        print(f"{'='*70}\n")
        raise


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    """
    Example usage:
    
    # One-time setup (run once)
    setup_animeinterp()
    install_dependencies()  # Optional if packages already installed
    download_model()
    
    # Run interpolation
    video_path = "/path/to/your/video.mp4"
    output = run_interpolation(video_path, fps=30)
    """
    
    print("\n" + "="*70)
    print("USAGE INSTRUCTIONS")
    print("="*70)
    print("""
1. First-time setup (run once):
   
   setup_animeinterp()
   install_dependencies()
   download_model()

2. Run interpolation:
   
   video_path = "/path/to/your/video.mp4"
   output = run_interpolation(video_path, fps=30)

3. For Colab/Jupyter notebooks, run each function separately to see progress.
    """)
    print("="*70 + "\n")
