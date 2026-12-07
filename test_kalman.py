#!/usr/bin/env python
"""
Test script for Kalman optimizer implementation.
This verifies the basic functionality without requiring a full dataset.
"""

import torch
import sys
import os

# Add the project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.kalman_utils import (
    initialize_gaussian_covariance,
    compute_projection_jacobian,
    compute_camera_pose_jacobian,
    compute_geometric_information,
    kalman_update_position,
    kalman_predict,
    create_process_noise,
)

from scene.kalman_optimizer import KalmanPositionOptimizer
from scene.gaussian_model import GaussianModel, KALMAN_AVAILABLE
from scene.cameras import Camera
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
import numpy as np


def create_test_camera():
    """Create a simple test camera."""
    from PIL import Image
    import io
    
    resolution = (800, 600)
    colmap_id = 0
    R = np.eye(3)
    T = np.array([0.0, 0.0, 5.0])  # Camera 5 units away
    FoVx = np.radians(60)
    FoVy = np.radians(45)
    depth_params = None
    invdepthmap = None
    image_name = "test"
    uid = 0
    
    # Create a proper PIL image
    image = Image.new('RGB', resolution, color=(128, 128, 128))
    
    camera = Camera(
        resolution=resolution,
        colmap_id=colmap_id,
        R=R,
        T=T,
        FoVx=FoVx,
        FoVy=FoVy,
        depth_params=depth_params,
        image=image,
        invdepthmap=invdepthmap,
        image_name=image_name,
        uid=uid,
        data_device="cuda"
    )
    
    return camera


def test_projection_jacobian():
    """Test projection Jacobian computation."""
    print("\n=== Testing Projection Jacobian ===")
    
    camera = create_test_camera()
    xyz = torch.randn(10, 3, device='cuda') * 2.0
    
    J = compute_projection_jacobian(xyz, camera)
    
    print(f"Input positions shape: {xyz.shape}")
    print(f"Jacobian shape: {J.shape}")
    print(f"Jacobian norm (mean): {J.norm(dim=[1,2]).mean().item():.6f}")
    
    assert J.shape == (10, 2, 3), f"Expected shape (10, 2, 3), got {J.shape}"
    print("✓ Projection Jacobian test passed")
    

def test_camera_pose_jacobian():
    """Test camera pose Jacobian computation."""
    print("\n=== Testing Camera Pose Jacobian ===")
    
    camera = create_test_camera()
    xyz = torch.randn(10, 3, device='cuda') * 2.0
    
    J_c, Sigma_c = compute_camera_pose_jacobian(xyz, camera, sigma_c=0.01)
    
    print(f"Input positions shape: {xyz.shape}")
    print(f"Camera pose Jacobian shape: {J_c.shape}")
    print(f"Camera covariance shape: {Sigma_c.shape}")
    
    assert J_c.shape == (10, 2, 6), f"Expected shape (10, 2, 6), got {J_c.shape}"
    assert Sigma_c.shape == (6, 6), f"Expected shape (6, 6), got {Sigma_c.shape}"
    print("✓ Camera pose Jacobian test passed")


def test_geometric_information():
    """Test geometric information matrix computation."""
    print("\n=== Testing Geometric Information ===")
    
    cameras = [create_test_camera() for _ in range(3)]
    xyz = torch.randn(10, 3, device='cuda') * 2.0
    
    I_geo, P_geo = compute_geometric_information(xyz, cameras)
    
    print(f"Input positions shape: {xyz.shape}")
    print(f"Information matrix shape: {I_geo.shape}")
    print(f"Geometric covariance shape: {P_geo.shape}")
    print(f"Mean covariance trace: {P_geo.diagonal(dim1=1, dim2=2).sum(dim=1).mean().item():.6f}")
    
    assert I_geo.shape == (10, 3, 3), f"Expected shape (10, 3, 3), got {I_geo.shape}"
    assert P_geo.shape == (10, 3, 3), f"Expected shape (10, 3, 3), got {P_geo.shape}"
    print("✓ Geometric information test passed")


def test_kalman_update():
    """Test Kalman update step."""
    print("\n=== Testing Kalman Update ===")
    
    N = 5
    xyz = torch.randn(N, 3, device='cuda')
    P = torch.eye(3, device='cuda').unsqueeze(0).expand(N, -1, -1) * 0.1
    
    # Simulate measurement
    m = 9  # 3x3 patch
    H = torch.randn(N, m, 3, device='cuda') * 0.1
    residual = torch.randn(N, m, device='cuda') * 0.01
    R = torch.eye(m, device='cuda').unsqueeze(0).expand(N, -1, -1) * 0.001
    
    xyz_new, P_new, K = kalman_update_position(xyz, P, residual, H, R)
    
    print(f"Initial position norm: {xyz.norm(dim=1).mean().item():.6f}")
    print(f"Updated position norm: {xyz_new.norm(dim=1).mean().item():.6f}")
    print(f"Initial covariance trace: {P.diagonal(dim1=1, dim2=2).sum(dim=1).mean().item():.6f}")
    print(f"Updated covariance trace: {P_new.diagonal(dim1=1, dim2=2).sum(dim=1).mean().item():.6f}")
    print(f"Kalman gain shape: {K.shape}")
    
    assert xyz_new.shape == xyz.shape, f"Position shape mismatch"
    assert P_new.shape == P.shape, f"Covariance shape mismatch"
    assert K.shape == (N, 3, m), f"Kalman gain shape mismatch"
    
    # Covariance should decrease after update
    initial_trace = P.diagonal(dim1=1, dim2=2).sum(dim=1).mean()
    updated_trace = P_new.diagonal(dim1=1, dim2=2).sum(dim=1).mean()
    assert updated_trace < initial_trace, \
        "Covariance should decrease after update"
    
    print("✓ Kalman update test passed")


def test_kalman_optimizer():
    """Test the full KalmanPositionOptimizer class."""
    print("\n=== Testing KalmanPositionOptimizer ===")
    
    N = 20
    xyz_init = torch.randn(N, 3, device='cuda') * 2.0
    cameras = [create_test_camera() for _ in range(3)]
    
    optimizer = KalmanPositionOptimizer(
        num_gaussians=N,
        xyz_init=xyz_init,
        p_init=0.1,
        p_min=0.001,
        q_value=1e-6,
        sigma_image=0.01,
        sigma_c=0.01,
        use_geometric_init=True,
        cameras=cameras,
        device='cuda'
    )
    
    print(f"Initial state shape: {optimizer.xyz.shape}")
    print(f"Initial covariance shape: {optimizer.P.shape}")
    print(f"Initial mean covariance trace: {optimizer.P.diagonal(dim1=1, dim2=2).sum(dim=1).mean().item():.6f}")
    
    # Test densification handling
    new_xyz = torch.randn(5, 3, device='cuda')
    parent_indices = torch.tensor([0, 1, 2, 3, 4], device='cuda')
    optimizer.handle_densification(new_xyz, parent_indices)
    
    print(f"After densification: {optimizer.num_gaussians} Gaussians")
    assert optimizer.num_gaussians == N + 5, "Densification failed"
    
    # Test pruning handling
    prune_mask = torch.zeros(optimizer.num_gaussians, dtype=torch.bool, device='cuda')
    prune_mask[:10] = True
    optimizer.handle_pruning(prune_mask)
    
    print(f"After pruning: {optimizer.num_gaussians} Gaussians")
    assert optimizer.num_gaussians == N + 5 - 10, "Pruning failed"
    
    # Test state dict
    state_dict = optimizer.get_state_dict()
    assert 'xyz' in state_dict
    assert 'P' in state_dict
    
    # Test load state dict
    optimizer.load_state_dict(state_dict)
    
    print("✓ KalmanPositionOptimizer test passed")


def test_gaussian_model_integration():
    """Test integration with GaussianModel."""
    print("\n=== Testing GaussianModel Integration ===")
    
    if not KALMAN_AVAILABLE:
        print("⚠ Kalman optimizer not available, skipping integration test")
        return
    
    # Create Gaussian model with Kalman
    gaussians = GaussianModel(
        sh_degree=3,
        optimizer_type="default",
        use_kalman=True,
        kalman_kwargs={
            'p_init': 0.1,
            'p_min': 0.001,
            'q_value': 1e-6,
        }
    )
    
    # Initialize with some points
    from utils.graphics_utils import BasicPointCloud
    pcd = BasicPointCloud(
        points=np.random.randn(100, 3).astype(np.float32) * 2.0,
        colors=np.random.rand(100, 3).astype(np.float32),
        normals=np.random.randn(100, 3).astype(np.float32)
    )
    
    from scene.cameras import Camera
    cameras = [create_test_camera() for _ in range(3)]
    cam_infos = [{'image_name': f'test_{i}'} for i in range(len(cameras))]
    
    # Create proper cam_infos list
    from collections import namedtuple
    CamInfo = namedtuple('CamInfo', ['image_name'])
    cam_infos = [CamInfo(image_name=f'test_{i}') for i in range(len(cameras))]
    
    gaussians.create_from_pcd(pcd, cam_infos, spatial_lr_scale=1.0)
    
    # Mock training args
    class MockArgs:
        percent_dense = 0.01
        position_lr_init = 0.00016
        position_lr_final = 0.0000016
        position_lr_delay_mult = 0.01
        position_lr_max_steps = 30000
        feature_lr = 0.0025
        opacity_lr = 0.025
        scaling_lr = 0.005
        rotation_lr = 0.001
        exposure_lr_init = 0.01
        exposure_lr_final = 0.001
        exposure_lr_delay_steps = 0
        exposure_lr_delay_mult = 0.0
        iterations = 30000
    
    gaussians.training_setup(MockArgs(), cameras=cameras)
    
    print(f"Created {gaussians.get_xyz.shape[0]} Gaussians")
    print(f"Kalman optimizer initialized: {gaussians.kalman_optimizer is not None}")
    
    if gaussians.kalman_optimizer is not None:
        print(f"Initial covariance trace: {gaussians.kalman_optimizer.P.diagonal(dim1=1, dim2=2).sum(dim=1).mean().item():.6f}")
        
        # Test capture/restore
        state = gaussians.capture()
        print(f"Captured state has {len(state)} elements")
        
        # Verify Kalman state is included
        assert state[-1] is not None, "Kalman state should be captured"
    
    print("✓ GaussianModel integration test passed")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Kalman Optimizer Test Suite")
    print("=" * 60)
    
    try:
        test_projection_jacobian()
        test_camera_pose_jacobian()
        test_geometric_information()
        test_kalman_update()
        test_kalman_optimizer()
        test_gaussian_model_integration()
        
        print("\n" + "=" * 60)
        print("All tests passed! ✓")
        print("=" * 60)
        return 0
    except Exception as e:
        print("\n" + "=" * 60)
        print(f"Test failed: {e}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
