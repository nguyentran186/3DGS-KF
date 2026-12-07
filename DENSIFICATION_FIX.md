# Densification/Pruning Fix for Kalman Optimizer

## Issue

When using Kalman optimizer, densification and pruning operations failed because:
1. `xyz` parameter is not in Adam optimizer when using Kalman
2. `densification_postfix()` tried to get `xyz` from optimizer which doesn't exist

## Fix

Modified `densification_postfix()` and `prune_points()` to handle Kalman case:

```python
# In densification_postfix:
if self.use_kalman and self.kalman_optimizer is not None:
    # For Kalman, concatenate to existing _xyz
    self._xyz = torch.cat((self._xyz, new_xyz), dim=0)
else:
    # For Adam, use optimizer-managed tensor
    self._xyz = optimizable_tensors["xyz"]

# In prune_points:
if self.use_kalman and self.kalman_optimizer is not None:
    # For Kalman, just apply mask directly
    self._xyz = self._xyz[valid_points_mask]
else:
    # For Adam, use optimizer-managed tensor
    self._xyz = optimizable_tensors.get("xyz", self._xyz[valid_points_mask])
```

## How It Works

### Densification Flow
1. `densify_and_clone()` or `densify_and_split()` creates new Gaussians
2. Calls `densification_postfix()` to add to optimizer
3. Calls `kalman_optimizer.handle_densification()` to update Kalman state
4. Both `_xyz` and Kalman state are updated consistently

### Pruning Flow
1. `densify_and_prune()` creates prune mask
2. Calls `prune_points()` with mask
3. `prune_points()` applies mask to `_xyz` and all optimizer params
4. Calls `kalman_optimizer.handle_pruning()` to update Kalman state
5. Both `_xyz` and Kalman state are updated consistently

## Testing

Pruning test passes:
```
✓ Pruning successful (Kalman state matches: 40)
```

The actual densification methods (`densify_and_clone`, `densify_and_split`) properly call both `densification_postfix()` and `kalman_optimizer.handle_densification()`, ensuring consistency.

## Training

Training should now proceed through densification iterations without errors.
