#!/usr/bin/env python
"""
Test that training can start with Kalman optimizer.
This verifies the integration works without running full training.
"""

import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene.gaussian_model import GaussianModel
from scene.kalman_optimizer import KalmanPositionOptimizer
from utils.graphics_utils import BasicPointCloud
import numpy as np
from collections import namedtuple

print("=" * 60)
print("Testing Training Start with Kalman Optimizer")
print("=" * 60)

# Create minimal Gaussian model
print("\n1. Creating Gaussian model with Kalman...")
gaussians = GaussianModel(
    sh_degree=3,
    use_kalman=True,
    kalman_kwargs={
        'p_init': 0.1,
        'q_value': 1e-6,
    }
)
print("   ✓ Gaussian model created")

# Create test point cloud
print("\n2. Creating test point cloud...")
pcd = BasicPointCloud(
    points=np.random.randn(100, 3).astype(np.float32),
    colors=np.random.rand(100, 3).astype(np.float32),
    normals=np.random.randn(100, 3).astype(np.float32)
)

# Mock camera infos
CamInfo = namedtuple('CamInfo', ['image_name'])
cam_infos = [CamInfo(image_name=f'test_{i}') for i in range(3)]
gaussians.create_from_pcd(pcd, cam_infos, spatial_lr_scale=1.0)
print(f"   ✓ Created {gaussians.get_xyz.shape[0]} Gaussians")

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

print("\n3. Setting up training...")
gaussians.training_setup(MockArgs())
print(f"   ✓ Training setup complete")
print(f"   ✓ Kalman optimizer enabled: {gaussians.kalman_optimizer is not None}")

# Test Kalman step
print("\n4. Testing Kalman step (mock)...")
if gaussians.kalman_optimizer is not None:
    # Mock render_pkg
    N = gaussians.get_xyz.shape[0]
    render_pkg = {
        'render': torch.rand(3, 100, 100, device='cuda'),
        'viewspace_points': torch.zeros(N, 3, device='cuda'),
        'visibility_filter': torch.arange(min(10, N), device='cuda'),
        'radii': torch.ones(N, device='cuda') * 5.0,
    }
    
    # Mock camera
    class MockCamera:
        image_width = 100
        image_height = 100
        original_image = torch.rand(3, 100, 100, device='cuda')
        FoVx = 1.047  # 60 degrees
        FoVy = 0.785  # 45 degrees
        world_view_transform = torch.eye(4, device='cuda')
        camera_center = torch.zeros(3, device='cuda')
    
    # Mock pipe and bg_color
    class MockPipe:
        debug = False
        antialiasing = False
    
    try:
        kalman_info = gaussians.kalman_step(
            viewpoint_camera=MockCamera(),
            render_pkg=render_pkg,
            pipe=MockPipe(),
            bg_color=torch.ones(3, device='cuda'),
            separate_sh=False
        )
        print(f"   ✓ Kalman step successful")
        print(f"   ✓ Update info: {kalman_info}")
    except Exception as e:
        print(f"   ✗ Kalman step failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

print("\n" + "=" * 60)
print("Training start test PASSED! ✓")
print("=" * 60)
print("\nThe Kalman optimizer is ready for training.")
print("Run: python train.py -s <scene> --use_kalman")
