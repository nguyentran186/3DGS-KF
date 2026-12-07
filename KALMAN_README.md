# Geometry-Aware Uncertainty Kalman Optimization for 3DGS

This implementation adds a Kalman filter-based optimizer for Gaussian positions to the original 3D Gaussian Splatting codebase. The original Adam optimization method is preserved and can be used alongside or instead of the Kalman optimizer.

## Overview

The Kalman optimizer treats Gaussian position estimation as a state estimation problem, where:
- Each Gaussian's 3D position is the state to be estimated
- Image residuals provide measurements
- Camera pose uncertainty is propagated into measurement uncertainty
- Geometric observability determines initial uncertainty

## Key Features

1. **Per-Gaussian State and Covariance**: Each Gaussian maintains its position estimate and a 3×3 covariance matrix representing uncertainty.

2. **Camera Uncertainty Propagation**: Camera pose uncertainty is propagated into image space, reducing the influence of observations from uncertain cameras.

3. **Geometric Observability**: Initial uncertainty is computed from the camera configuration - Gaussians observed from diverse viewpoints have lower uncertainty.

4. **Hybrid Optimization**: Kalman updates Gaussian positions while Adam optimizes other parameters (scale, rotation, opacity, SH).

5. **Densification-Aware**: New Gaussians inherit uncertainty from parents during densification.

## Mathematical Formulation

### State Representation
For each Gaussian \(i\):
- State: \(\mathbf{x}_i = \boldsymbol{\mu}_i \in \mathbb{R}^3\) (position)
- Covariance: \(P_i \in \mathbb{R}^{3 \times 3}\) (position uncertainty)

### Kalman Filter Steps

**Prediction** (random walk model):
\[
\mathbf{x}_i^{(t,-)} = \mathbf{x}_i^{(t-1,+)}
\]
\[
P_i^{(t,-)} = P_i^{(t-1,+)} + Q
\]

**Update**:
\[
\mathbf{e}_{ik} = I_k^{GT}|_{\Omega_{ik}} - \hat{I}_k^{(t)}|_{\Omega_{ik}} \quad \text{(innovation)}
\]
\[
S_{ik} = H_{ik} P_i^{(t,-)} H_{ik}^T + R_{ik} \quad \text{(innovation covariance)}
\]
\[
K_{ik} = P_i^{(t,-)} H_{ik}^T S_{ik}^{-1} \quad \text{(Kalman gain)}
\]
\[
\mathbf{x}_i^{(t,+)} = \mathbf{x}_i^{(t,-)} + K_{ik} \mathbf{e}_{ik} \quad \text{(state update)}
\]
\[
P_i^{(t,+)} = (I - K_{ik} H_{ik}) P_i^{(t,-)} (I - K_{ik} H_{ik})^T + K_{ik} R_{ik} K_{ik}^T \quad \text{(covariance update)}
\]

where:
- \(H_{ik} = \frac{\partial \hat{I}_k}{\partial \boldsymbol{\mu}_i}\) is the measurement Jacobian
- \(R_{ik} = \sigma_{image}^2 I + J_{c,ik} \Sigma_{c_k} J_{c,ik}^T\) is the measurement noise

## Usage

### Command Line

Enable Kalman optimization by adding the `--use_kalman` flag:

```bash
python train.py -s <scene_path> --use_kalman
```

### Kalman Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--use_kalman` | False | Enable Kalman optimization for positions |
| `--kalman_p_init` | 0.1 | Initial covariance scale |
| `--kalman_p_min` | 0.001 | Minimum covariance (prevents overconfidence) |
| `--kalman_q_value` | 1e-6 | Process noise (allows continued learning) |
| `--kalman_sigma_image` | 0.01 | Image observation noise |
| `--kalman_sigma_c` | 0.01 | Camera pose uncertainty |
| `--kalman_use_geometric_init` | True | Use geometric observability for initialization |
| `--kalman_patch_size` | 3 | Size of image patch for measurements |

### Example Commands

**Basic Kalman optimization:**
```bash
python train.py -s scenes/bicycle --use_kalman
```

**Kalman with custom parameters:**
```bash
python train.py -s scenes/bicycle --use_kalman \
    --kalman_p_init 0.05 \
    --kalman_q_value 1e-5 \
    --kalman_sigma_c 0.05
```

**Compare with original Adam:**
```bash
# Original Adam
python train.py -s scenes/bicycle --optimizer_type default

# Kalman for positions, Adam for others
python train.py -s scenes/bicycle --use_kalman
```

## Implementation Details

### Modified Files

1. **`scene/gaussian_model.py`**: Added Kalman optimizer integration
   - `use_kalman` flag and `kalman_kwargs` in constructor
   - `kalman_step()` method for position updates
   - Modified `training_setup()` to handle Kalman initialization
   - Updated densification/pruning to maintain Kalman state
   - Extended `capture()`/`restore()` for checkpointing

2. **`train.py`**: Updated training loop
   - Initialize Kalman optimizer when enabled
   - Call `kalman_step()` instead of Adam for positions
   - Continue using Adam for other parameters

3. **`arguments/__init__.py`**: Added Kalman parameters

### New Files

1. **`utils/kalman_utils.py`**: Core Kalman utilities
   - Projection Jacobian computation
   - Camera pose Jacobian computation
   - Geometric information matrix
   - Kalman update/predict steps

2. **`scene/kalman_optimizer.py`**: Main Kalman optimizer class
   - `KalmanPositionOptimizer` class
   - State management (position + covariance)
   - Densification/pruning handling
   - Statistics tracking

3. **`test_kalman.py`**: Test suite
   - Unit tests for all components
   - Integration tests with GaussianModel

## Comparison with Original Method

| Aspect | Original 3DGS | Kalman (Ours) |
|--------|--------------|---------------|
| Position optimization | Adam gradient descent | Kalman filtering |
| Uncertainty modeling | None | Per-Gaussian covariance |
| Camera uncertainty | Ignored | Propagated to measurements |
| Geometric awareness | Implicit | Explicit observability |
| Other parameters | Adam | Adam (unchanged) |

## Experimental Recommendations

Following the proposed experimental plan:

| Experiment | Method | Purpose |
|------------|--------|---------|
| Baseline | Original 3DGS | Reference |
| E1 | Kalman + constant R | Test Kalman alone |
| E2 | E1 + camera uncertainty | Test pose-aware reliability |
| E3 | E2 + geometric uncertainty | Test viewpoint observability |
| E4 | E3 + adaptive updates | Test periodic geometry updates |

### Metrics to Track

- **Standard**: PSNR, SSIM, LPIPS
- **Novel**: Position stability, update magnitudes, covariance evolution
- **Robustness**: Performance with perturbed camera poses

## Important Considerations

### 1. Avoiding Double Updates

When using Kalman, **do not** apply Adam updates to positions simultaneously. The code handles this automatically by removing `xyz` from the Adam parameter groups when `use_kalman=True`.

### 2. Process Noise Tuning

The process noise `Q` controls how much the filter "forgets" past information:
- Too small: Filter becomes overconfident and resistant to corrections
- Too large: Filter behaves like gradient descent with high learning rate

Recommended: Start with `q_value=1e-6` and adjust based on covariance evolution.

### 3. Camera Uncertainty

If camera pose covariance is unavailable (common case), use an assumed uncertainty:
```bash
--kalman_sigma_c 0.01  # Adjust based on scene scale
```

### 4. Computational Overhead

The Kalman update adds overhead:
- Jacobian computation: O(N × m × 3) per visible Gaussian
- Covariance update: O(N × 3³) per iteration

For large scenes, consider:
- Increasing `--kalman_update_interval` (update less frequently)
- Using smaller `--kalman_patch_size`
- Disabling geometric updates after initialization

### 5. Numerical Stability

The implementation uses:
- Joseph form covariance update (more stable than standard form)
- Covariance clamping to prevent divergence
- Regularization in matrix inversions

## Testing

Run the test suite:
```bash
python test_kalman.py
```

Expected output:
```
============================================================
All tests passed! ✓
============================================================
```

## Checkpointing

Kalman state is automatically saved/loaded with checkpoints:
```bash
# Save checkpoint (automatic at specified iterations)
# Load checkpoint
python train.py -s scenes/bicycle --use_kalman --start_checkpoint scenes/bicycle/chkpnt30000.pth
```

## Limitations and Future Work

1. **Block-Diagonal Approximation**: Each Gaussian is updated independently, ignoring correlations between overlapping Gaussians.

2. **Linearization**: The measurement model is linearized around the current estimate, which may be inaccurate for large residuals.

3. **Patch Attribution**: Image residuals are attributed to individual Gaussians, but alpha compositing means pixels receive contributions from multiple Gaussians.

4. **Future Extensions**:
   - Extend Kalman to scale, rotation, opacity
   - Joint optimization of camera poses and Gaussian positions
   - Adaptive process noise based on innovation statistics
   - Sparse/efficient implementations for large scenes

## Citation

If you use this implementation in your research, please cite the original 3DGS paper:

```bibtex
@Article{kerbl3Dgaussians,
  author = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
  title = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
  journal = {ACM Transactions on Graphics},
  volume = {42},
  number = {4},
  year = {2023},
  url = {https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/}
}
```

## License

This implementation follows the same license as the original 3DGS codebase. See `LICENSE.md` for details.
