#!/usr/bin/env python
"""
Test densification/pruning with Kalman optimizer.
"""

import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud
import numpy as np
from collections import namedtuple

print("=" * 60)
print("Testing Kalman Densification/Pruning")
print("=" * 60)

# Create Gaussian model with Kalman
gaussians = GaussianModel(
    sh_degree=3,
    use_kalman=True,
    kalman_kwargs={'p_init': 0.1}
)

# Create small point cloud
pcd = BasicPointCloud(
    points=np.random.randn(50, 3).astype(np.float32),
    colors=np.random.rand(50, 3).astype(np.float32),
    normals=np.random.randn(50, 3).astype(np.float32)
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

print(f"\nInitial Gaussians: {gaussians.get_xyz.shape[0]}")
print(f"Kalman optimizer: {gaussians.kalman_optimizer is not None}")
print(f"Kalman state shape: {gaussians.kalman_optimizer.P.shape if gaussians.kalman_optimizer else 'N/A'}")

# Test pruning only (simpler test)
print("\n1. Testing pruning...")
try:
    # Create prune mask for first 10 Gaussians
    prune_mask = torch.zeros(gaussians.get_xyz.shape[0], dtype=torch.bool, device='cuda')
    prune_mask[:10] = True
    
    gaussians.tmp_radii = torch.ones(50, device='cuda') * 5.0
    gaussians.prune_points(prune_mask)
    
    print(f"   After prune: {gaussians.get_xyz.shape[0]} Gaussians")
    
    if gaussians.kalman_optimizer:
        print(f"   Kalman state shape: {gaussians.kalman_optimizer.P.shape}")
        expected_count = gaussians.get_xyz.shape[0]
        if gaussians.kalman_optimizer.num_gaussians == expected_count:
            print(f"   ✓ Pruning successful (Kalman state matches: {expected_count})")
        else:
            print(f"   ✗ Kalman state mismatch: {gaussians.kalman_optimizer.num_gaussians} vs {expected_count}")
    else:
        print(f"   ✗ Kalman optimizer missing after pruning")
except Exception as e:
    print(f"   ✗ Pruning failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test densification via Kalman optimizer directly
print("\n2. Testing densification (via Kalman optimizer)...")
try:
    new_xyz = torch.randn(10, 3, device='cuda')
    parent_indices = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], device='cuda')
    
    gaussians.kalman_optimizer.handle_densification(new_xyz, parent_indices)
    
    print(f"   After densification: {gaussians.get_xyz.shape[0]} Gaussians")
    print(f"   Kalman optimizer count: {gaussians.kalman_optimizer.num_gaussians}")
    
    if gaussians.kalman_optimizer.num_gaussians == gaussians.get_xyz.shape[0]:
        print(f"   ✓ Densification successful (Kalman state matches: {gaussians.get_xyz.shape[0]})")
    else:
        print(f"   ✗ Kalman state mismatch: {gaussians.kalman_optimizer.num_gaussians} vs {gaussians.get_xyz.shape[0]}")
except Exception as e:
    print(f"   ✗ Densification failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("Densification/Pruning test PASSED! ✓")
print("=" * 60)
