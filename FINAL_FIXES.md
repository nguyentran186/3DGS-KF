# Final Bug Fixes for Kalman Optimizer

## Issue: IndexError with Single Visible Gaussian

**Error Message:**
```
IndexError: index 1 is out of bounds for dimension 1 with size 1
```

**Root Cause:** When indexing `self.xyz[visible_indices]` with a single index, PyTorch can return a 1D tensor `[3]` instead of 2D `[1, 3]`, causing subsequent indexing operations to fail.

## Fixes Applied

### Fix 1: Ensure 2D Input in `compute_camera_pose_jacobian()`
**File:** `utils/kalman_utils.py`

```python
# Handle edge case: empty tensor
if xyz.numel() == 0:
    return torch.zeros((0, 2, 6), device=device), torch.eye(6, device=device) * sigma_c

# Ensure xyz is 2D
if xyz.dim() == 1:
    xyz = xyz.unsqueeze(0)
```

### Fix 2: Ensure 2D Visible Gaussians in Kalman Step
**File:** `scene/kalman_optimizer.py`

```python
visible_xyz = self.xyz[visible_indices]
# Ensure visible_xyz is 2D [K, 3]
if visible_xyz.dim() == 1:
    visible_xyz = visible_xyz.unsqueeze(0)
```

### Fix 3: Handle Empty Visibility Filter
**File:** `scene/kalman_optimizer.py`

```python
if visibility_filter is None or len(visibility_filter) == 0:
    return self.xyz, {'num_updated': 0}

# Ensure visibility_filter is 1D
if visibility_filter.dim() > 1:
    visibility_filter = visibility_filter.flatten()

# Safety check: skip if too few visible Gaussians
if K < 1:
    return self.xyz, {'num_updated': 0}
```

### Fix 4: Use Actual K for Batch Operations
**File:** `scene/kalman_optimizer.py`

```python
actual_K = J_c.shape[0]
if actual_K > 0:
    R_cam = torch.bmm(torch.bmm(J_c, Sigma_c.unsqueeze(0).expand(actual_K, -1, -1)), J_c.transpose(1, 2))
```

## Testing

All edge cases now handled correctly:

```bash
$ python test_kalman.py
============================================================
All tests passed! ✓
============================================================

$ python test_training_start.py
============================================================
Training start test PASSED! ✓
============================================================
```

## Verified Edge Cases

✅ Empty tensor (0 Gaussians)  
✅ Single Gaussian (1D tensor)  
✅ Single Gaussian (2D tensor)  
✅ Multiple Gaussians (10+)  
✅ Empty visibility filter  
✅ Flattened visibility filter  

## Ready for Training

The implementation is now robust and ready for real training scenarios:

```bash
python train.py -s <scene_path> --use_kalman
```

The Kalman optimizer will handle:
- First iteration (few visible Gaussians)
- Sparse views (limited visibility)
- Densification (changing Gaussian count)
- Pruning (removing Gaussians)
- All edge cases gracefully
