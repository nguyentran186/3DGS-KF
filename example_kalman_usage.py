#!/usr/bin/env python
"""
Example usage of the Geometry-Aware Uncertainty Kalman Optimizer for 3DGS.

This script demonstrates how to use the Kalman optimizer in different scenarios.
"""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def example_basic_usage():
    """
    Example 1: Basic Kalman optimization.
    
    This is the simplest way to enable Kalman optimization.
    """
    print("=" * 60)
    print("Example 1: Basic Kalman Usage")
    print("=" * 60)
    print("""
Command:
    python train.py -s <scene_path> --use_kalman

This will:
- Use Kalman filter for Gaussian position updates
- Use Adam for scale, rotation, opacity, and SH
- Initialize covariance using geometric observability
- Use default parameters (p_init=0.1, q_value=1e-6, etc.)
""")


def example_custom_parameters():
    """
    Example 2: Custom Kalman parameters.
    
    Adjust Kalman parameters for specific scenarios.
    """
    print("=" * 60)
    print("Example 2: Custom Parameters")
    print("=" * 60)
    print("""
Command:
    python train.py -s <scene_path> --use_kalman \\
        --kalman_p_init 0.05 \\
        --kalman_p_min 0.0005 \\
        --kalman_q_value 1e-5 \\
        --kalman_sigma_image 0.02 \\
        --kalman_sigma_c 0.05

Parameter guide:
- p_init: Lower = more confident initial positions
- p_min: Prevent overconfidence (lower = more confident)
- q_value: Higher = more adaptive, lower = more stable
- sigma_image: Higher = trust measurements less
- sigma_c: Higher = more camera pose uncertainty
""")


def example_noisy_cameras():
    """
    Example 3: Scenes with noisy camera poses.
    
    When camera poses are uncertain (e.g., from COLMAP with high reprojection error).
    """
    print("=" * 60)
    print("Example 3: Noisy Camera Poses")
    print("=" * 60)
    print("""
Command:
    python train.py -s <scene_path> --use_kalman \\
        --kalman_sigma_c 0.1 \\
        --kalman_use_geometric_init True

Rationale:
- High sigma_c (0.1) reduces trust in individual camera observations
- Geometric initialization still uses multi-view constraints
- Filter will be more conservative in position updates

Expected behavior:
- Slower convergence but more robust to camera errors
- Lower risk of overfitting to incorrect camera poses
""")


def example_high_quality():
    """
    Example 4: High-quality reconstruction with accurate cameras.
    
    When camera poses are very accurate (e.g., synthetic data or lab capture).
    """
    print("=" * 60)
    print("Example 4: High-Quality Reconstruction")
    print("=" * 60)
    print("""
Command:
    python train.py -s <scene_path> --use_kalman \\
        --kalman_sigma_c 0.001 \\
        --kalman_p_init 0.01 \\
        --kalman_q_value 1e-7

Rationale:
- Low sigma_c (0.001) indicates confident camera poses
- Low p_init allows rapid initial convergence
- Low q_value for stable final optimization

Expected behavior:
- Fast initial convergence
- Precise final positions
- Low final uncertainty
""")


def example_comparison():
    """
    Example 5: Comparing Kalman vs. Adam.
    
    Run both methods on the same scene for comparison.
    """
    print("=" * 60)
    print("Example 5: Method Comparison")
    print("=" * 60)
    print("""
# Original Adam optimization
python train.py -s scenes/bicycle \\
    --optimizer_type default \\
    --iterations 30000 \\
    -m output/bicycle_adam

# Kalman optimization
python train.py -s scenes/bicycle \\
    --use_kalman \\
    --iterations 30000 \\
    -m output/bicycle_kalman

# Compare results
python metrics.py -m output/bicycle_adam output/bicycle_kalman

Metrics to compare:
- PSNR, SSIM, LPIPS (image quality)
- Training time
- Position stability (if tracking enabled)
- Robustness to camera perturbations
""")


def example_sparse_adam():
    """
    Example 6: Kalman with Sparse Adam.
    
    Combine Kalman positions with Sparse Adam for other parameters.
    """
    print("=" * 60)
    print("Example 6: Kalman + Sparse Adam")
    print("=" * 60)
    print("""
Command:
    python train.py -s <scene_path> \\
        --use_kalman \\
        --optimizer_type sparse_adam

Benefits:
- Kalman: Uncertainty-aware position updates
- Sparse Adam: Efficient updates for visible Gaussians only
- Combined: Best of both approaches

Note: Requires the accelerated rasterizer with SparseGaussianAdam support.
""")


def example_checkpoint_resume():
    """
    Example 7: Resuming from checkpoint.
    
    Continue training with Kalman from a saved checkpoint.
    """
    print("=" * 60)
    print("Example 7: Checkpoint Resume")
    print("=" * 60)
    print("""
# Start Kalman training
python train.py -s scenes/bicycle --use_kalman -m output/bicycle_kalman

# Resume from checkpoint (automatically loads Kalman state)
python train.py -s scenes/bicycle \\
    --use_kalman \\
    -m output/bicycle_kalman \\
    --start_checkpoint output/bicycle_kalman/chkpnt15000.pth

The Kalman state (positions + covariances) is automatically saved and restored.
""")


def example_programmatic_usage():
    """
    Example 8: Programmatic usage in custom code.
    
    Use Kalman optimizer directly in custom training loops.
    """
    print("=" * 60)
    print("Example 8: Programmatic Usage")
    print("=" * 60)
    print("""
from scene.gaussian_model import GaussianModel
from scene.kalman_optimizer import KalmanPositionOptimizer

# Create Gaussian model with Kalman
gaussians = GaussianModel(
    sh_degree=3,
    use_kalman=True,
    kalman_kwargs={
        'p_init': 0.1,
        'q_value': 1e-6,
        'sigma_c': 0.01,
    }
)

# Initialize
gaussians.create_from_pcd(pcd, cam_infos, spatial_lr_scale=1.0)
gaussians.training_setup(training_args, cameras=cameras)

# In training loop:
# 1. Render
render_pkg = render(camera, gaussians, pipe, bg_color)

# 2. Compute loss and backprop (for non-position parameters)
loss.backward()

# 3. Kalman update for positions
kalman_info = gaussians.kalman_step(
    viewpoint_camera=camera,
    render_pkg=render_pkg,
    pipe=pipe,
    bg_color=bg_color
)

# 4. Adam step for other parameters
optimizer.step()
optimizer.zero_grad()

# 5. Access Kalman statistics
stats = gaussians.kalman_optimizer.get_statistics()
print(f"Mean update: {stats['mean_update_mag']:.6f}")
print(f"Mean uncertainty: {stats['mean_cov_trace']:.6f}")
""")


def example_monitoring():
    """
    Example 9: Monitoring Kalman optimization.
    
    Track Kalman-specific metrics during training.
    """
    print("=" * 60)
    print("Example 9: Monitoring Optimization")
    print("=" * 60)
    print("""
In train.py, add monitoring code:

if gaussians.use_kalman and gaussians.kalman_optimizer is not None:
    # Get statistics
    stats = gaussians.kalman_optimizer.get_statistics()
    
    # Log to TensorBoard
    if tb_writer and iteration % 10 == 0:
        tb_writer.add_scalar('kalman/mean_update_mag', 
                            stats['mean_update_mag'], iteration)
        tb_writer.add_scalar('kalman/mean_cov_trace', 
                            stats['mean_cov_trace'], iteration)
        tb_writer.add_scalar('kalman/total_updates', 
                            stats['total_updates'], iteration)
    
    # Get per-Gaussian uncertainty
    uncertainty = gaussians.kalman_optimizer.get_position_uncertainty()
    
    # Analyze high-uncertainty Gaussians
    high_uncertainty_mask = uncertainty > uncertainty.mean() + 2 * uncertainty.std()
    print(f"High uncertainty Gaussians: {high_uncertainty_mask.sum().item()}")

What to monitor:
- mean_update_mag: Should decrease over time
- mean_cov_trace: Should decrease (filter becoming more confident)
- If covariance grows: Increase q_value or sigma_image
- If updates are too small: Decrease sigma_image or increase q_value
""")


def main():
    """Display all examples."""
    parser = argparse.ArgumentParser(
        description="Kalman Optimizer Usage Examples"
    )
    parser.add_argument(
        "--example", "-e",
        type=int,
        choices=range(1, 10),
        help="Show specific example (1-9)"
    )
    args = parser.parse_args()
    
    examples = [
        example_basic_usage,
        example_custom_parameters,
        example_noisy_cameras,
        example_high_quality,
        example_comparison,
        example_sparse_adam,
        example_checkpoint_resume,
        example_programmatic_usage,
        example_monitoring,
    ]
    
    if args.example:
        examples[args.example - 1]()
    else:
        print("\n" + "=" * 60)
        print("Geometry-Aware Uncertainty Kalman Optimizer")
        print("Usage Examples")
        print("=" * 60)
        print("\nAvailable examples:")
        for i, example in enumerate(examples, 1):
            print(f"  {i}. {example.__doc__.strip().split(chr(10))[0]}")
        print("\nRun with --example N to see a specific example.")
        print("Example: python example_kalman_usage.py --example 1\n")
        
        # Show first example
        example_basic_usage()


if __name__ == "__main__":
    main()
