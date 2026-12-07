#!/usr/bin/env python
"""
Performance test for Kalman optimizer.
Tests that Kalman step is fast enough for training.
"""

import torch
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud
import numpy as np
from collections import namedtuple

print("=" * 60)
print("Kalman Optimizer Performance Test")
print("=" * 60)

# Test with different Gaussian counts
test_counts = [1000, 10000, 50000]

for N in test_counts:
    print(f"\nTesting with {N} Gaussians...")
    
    # Create Gaussian model
    gaussians = GaussianModel(
        sh_degree=3,
        use_kalman=True,
        kalman_kwargs={'p_init': 0.1}
    )
    
    # Create point cloud
    pcd = BasicPointCloud(
        points=np.random.randn(N, 3).astype(np.float32),
        colors=np.random.rand(N, 3).astype(np.float32),
        normals=np.random.randn(N, 3).astype(np.float32)
    )
    
    CamInfo = namedtuple('CamInfo', ['image_name'])
    cam_infos = [CamInfo(image_name=f'test_{i}') for i in range(3)]
    gaussians.create_from_pcd(pcd, cam_infos, spatial_lr_scale=1.0)
    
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
    
    gaussians.training_setup(MockArgs())
    
    # Mock render_pkg with many visible Gaussians
    visible_count = min(5000, N)  # Simulate 5000 visible Gaussians
    render_pkg = {
        'render': torch.rand(3, 800, 600, device='cuda'),
        'viewspace_points': torch.zeros(N, 3, device='cuda'),
        'visibility_filter': torch.arange(visible_count, device='cuda'),
        'radii': torch.ones(N, device='cuda') * 5.0,
    }
    
    class MockCamera:
        image_width = 800
        image_height = 600
        original_image = torch.rand(3, 800, 600, device='cuda')
        FoVx = 1.047
        FoVy = 0.785
        world_view_transform = torch.eye(4, device='cuda')
        camera_center = torch.zeros(3, device='cuda')
    
    class MockPipe:
        debug = False
        antialiasing = False
    
    # Warm-up
    _ = gaussians.kalman_step(
        viewpoint_camera=MockCamera(),
        render_pkg=render_pkg,
        pipe=MockPipe(),
        bg_color=torch.ones(3, device='cuda'),
        separate_sh=False
    )
    torch.cuda.synchronize()
    
    # Time the Kalman step
    start = time.time()
    for _ in range(10):
        kalman_info = gaussians.kalman_step(
            viewpoint_camera=MockCamera(),
            render_pkg=render_pkg,
            pipe=MockPipe(),
            bg_color=torch.ones(3, device='cuda'),
            separate_sh=False
        )
    torch.cuda.synchronize()
    elapsed = (time.time() - start) / 10
    
    print(f"  Visible Gaussians: {visible_count}")
    print(f"  Average time per step: {elapsed*1000:.2f} ms")
    print(f"  Updates per second: {1.0/elapsed:.1f}")
    
    if elapsed < 0.1:  # Less than 100ms
        print(f"  ✓ FAST - Suitable for training")
    elif elapsed < 0.5:  # Less than 500ms
        print(f"  ✓ ACCEPTABLE - Use with kalman_update_interval=10")
    else:
        print(f"  ⚠ SLOW - Increase kalman_update_interval")

print("\n" + "=" * 60)
print("Performance test complete!")
print("=" * 60)
print("\nRecommendation:")
print("- For large scenes (>50k Gaussians), use --kalman_update_interval 10")
print("- For small scenes (<10k Gaussians), use --kalman_update_interval 1")
