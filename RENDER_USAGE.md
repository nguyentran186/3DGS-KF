# Render Training Comparisons - Quick Guide

## ✅ Script is Working

The `render_train_comparison.py` script successfully renders training views side-by-side with ground truth.

## Quick Start

```bash
python render_train_comparison.py \
    --model_path output/train_original/ \
    --data_path ../data/train/
```

## What It Does

1. Loads your trained 3DGS model (auto-detects latest checkpoint)
2. Renders training camera views
3. Saves **side-by-side comparisons**: `Ground Truth | Rendered`

## Output Example

```
train_comparison/
├── 00001.jpg.png      ← [Ground Truth | Rendered]
├── 00002.jpg.png
├── 00003.jpg.png
└── summary_grid.png   ← 2x2 grid of first views
```

Each image is formatted as:
```
┌─────────────────────┬─────────────────────┐
│                     │                     │
│   Ground Truth      │     Rendered        │
│   (Original)        │   (Your Model)      │
│                     │                     │
└─────────────────────┴─────────────────────┘
```

## Common Commands

### Default (10 views, latest checkpoint)
```bash
python render_train_comparison.py \
    --model_path output/train_original/ \
    --data_path ../data/train/
```

### More views (50 views)
```bash
python render_train_comparison.py \
    --model_path output/train_original/ \
    --data_path ../data/train/ \
    --num_views 50
```

### Specific iteration
```bash
# Iteration 7000
python render_train_comparison.py \
    --model_path output/train_original/ \
    --data_path ../data/train/ \
    --iteration 7000

# Iteration 30000
python render_train_comparison.py \
    --model_path output/train_original/ \
    --data_path ../data/train/ \
    --iteration 30000
```

### Sample views (every 30th view)
```bash
python render_train_comparison.py \
    --model_path output/train_original/ \
    --data_path ../data/train/ \
    --num_views 10 \
    --skip 30
```

### Custom output directory
```bash
python render_train_comparison.py \
    --model_path output/train_original/ \
    --data_path ../data/train/ \
    --output_dir comparisons/final/
```

## Compare Adam vs Kalman

```bash
# Render Adam results
python render_train_comparison.py \
    --model_path output/adam \
    --data_path ../data/train/ \
    --output_dir comparisons/adam/

# Render Kalman results
python render_train_comparison.py \
    --model_path output/kalman \
    --data_path ../data/train/ \
    --output_dir comparisons/kalman/

# Then open both directories and compare!
```

## Checkpoint Detection

The script automatically finds checkpoints in these formats:
- `point_cloud/iteration_7000/` ✓ (new format)
- `point_cloud/iteration_30000/` ✓
- `chkpnt7000.pth` ✓ (old format)

## Viewing Results

Open the PNG files with any image viewer:

```bash
# Linux
eog train_comparison/00001.jpg.png &

# Or copy to your local machine and view
scp user@server:/workspace/gaussian-splatting/train_comparison/*.png ./
```

## Tips

**Quick preview (5 views):**
```bash
python render_train_comparison.py --model_path output/train_original/ --num_views 5
```

**Track training progress:**
```bash
# Compare iteration 7000
python render_train_comparison.py --iteration 7000 --output_dir progress/iter7k/

# Compare iteration 30000
python render_train_comparison.py --iteration 30000 --output_dir progress/iter30k/
```

**Wide coverage:**
```bash
# 20 views spread across dataset
python render_train_comparison.py --num_views 20 --skip 15
```

## Current Results

✅ **Successfully rendered 3 views** from `output/train_original/`
- Model has 1,075,751 Gaussians
- 301 training cameras available
- Output saved to `train_comparison/`

## Next Steps

1. **Open the images** to visually inspect rendering quality
2. **Compare iterations** (7000 vs 30000) to see training progress
3. **Compare methods** (Adam vs Kalman) when both are trained
4. **Run metrics.py** for quantitative PSNR/SSIM evaluation

---

**That's it!** The script is ready to use for visual comparison of your 3DGS renderings.
