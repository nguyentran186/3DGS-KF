# Rendering Comparison Guide

This guide shows how to compare rendered outputs from your trained 3DGS models with ground truth images.

## Quick Comparison (Single View)

Use `quick_compare.py` for a fast single-view comparison:

```bash
# Compare latest checkpoint
python quick_compare.py \
    --model_path output/b6b5a0d8-8 \
    --data_path ../data/train/ \
    --view_idx 0

# Compare specific iteration
python quick_compare.py \
    --model_path output/b6b5a0d8-8 \
    --data_path ../data/train/ \
    --iteration 30000 \
    --view_idx 5
```

**Output:**
- `render_comparison/rendered.png` - Rendered image
- `render_comparison/ground_truth.png` - Ground truth image
- `render_comparison/comparison.png` - Side-by-side with error map

## Full Comparison (Multiple Views)

Use `compare_renderings.py` to compare multiple models across multiple views:

```bash
# Compare Adam vs Kalman
python compare_renderings.py \
    --models output/adam output/kalman \
    --model_names "Adam (Original)" "Kalman (Ours)" \
    --data_path ../data/train/ \
    --output_dir comparisons/ \
    --num_views 20
```

**Output:**
- Individual comparison images for each view and model
- Summary table with average PSNR/SSIM metrics

## Compare Training Progress

To see how rendering quality improves during training:

```bash
# Compare different iterations
python compare_renderings.py \
    --models output/model \
    --model_names "Iter 7000" \
    --data_path ../data/train/ \
    --iteration 7000 \
    --num_views 10

# Then repeat for iteration 30000
python compare_renderings.py \
    --models output/model \
    --model_names "Iter 30000" \
    --data_path ../data/train/ \
    --iteration 30000 \
    --num_views 10
```

## Manual Rendering Script

For custom rendering needs, use this template:

```python
import torch
from scene import Scene, GaussianModel
from gaussian_renderer import render
from argparse import Namespace

# Load model
gaussians = GaussianModel(sh_degree=3)
scene = Scene(None, gaussians, load_iteration=30000, model_path="output/model")

# Setup
bg_color = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
pipe = Namespace(
    convert_SHs_python=False,
    compute_cov3D_python=False,
    debug=False
)

# Get camera
camera = scene.getTrainCameras()[0]

# Render
with torch.no_grad():
    render_pkg = render(camera, gaussians, pipe, bg_color)
    rendered = render_pkg["render"]

# Get ground truth
gt = camera.original_image.cuda()

# Calculate PSNR
from utils.image_utils import psnr
psnr_val = psnr(rendered, gt).mean().item()
print(f"PSNR: {psnr_val:.2f} dB")

# Save image
from PIL import Image
import numpy as np
rendered_np = (rendered.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
Image.fromarray(rendered_np).save("rendering.png")
```

## Expected Output

### For Adam (Original Method)
Typical metrics at iteration 30000:
- PSNR: 25-30 dB (depends on dataset)
- SSIM: 0.85-0.95
- Training time: ~30 minutes

### For Kalman (Your Method)
Expected metrics (research in progress):
- PSNR: Similar or slightly lower than Adam initially
- SSIM: May differ due to uncertainty-aware optimization
- Training time: Slightly slower due to Kalman updates

## Troubleshooting

### "No checkpoint found"
Make sure training completed at least one save iteration. Checkpoints are saved at iterations specified by `--save_iterations` (default: 7000, 30000).

### "No cameras found"
The `--data_path` should point to the dataset directory containing the camera poses (usually COLMAP format).

### CUDA out of memory
Reduce resolution or use fewer views:
```bash
python quick_compare.py --model_path output/model --resolution 0.5
python compare_renderings.py --num_views 5
```

## Metrics Explanation

**PSNR (Peak Signal-to-Noise Ratio)**
- Higher is better
- Typical range: 20-35 dB for 3DGS
- Measures pixel-wise reconstruction error

**SSIM (Structural Similarity Index)**
- Higher is better (max = 1.0)
- Typical range: 0.80-0.98 for 3DGS
- Measures perceptual similarity

**Error Map**
- Shows absolute difference between rendered and ground truth
- Blue = low error, Red = high error
- Useful for identifying problem areas

## Example Workflow

1. **Train both methods:**
   ```bash
   # Original Adam
   python train.py -s ../data/train/ -m output/adam
   
   # Your Kalman method
   python train.py -s ../data/train/ --use_kalman -m output/kalman
   ```

2. **Compare renderings:**
   ```bash
   python compare_renderings.py \
       --models output/adam output/kalman \
       --model_names "Adam" "Kalman" \
       --data_path ../data/train/ \
       --num_views 20
   ```

3. **Review results:**
   - Check `comparisons/` directory for images
   - Review summary table for average metrics
   - Identify which method performs better for your use case

## Next Steps

After comparing:
1. **Quantitative analysis**: Use `metrics.py` for full dataset evaluation
2. **Visual inspection**: Review comparison images for artifacts
3. **Parameter tuning**: Adjust Kalman parameters based on results
4. **Documentation**: Record findings for your research

---

**Questions?** See the main `KALMAN_README.md` for algorithm details.
