# Simple Rendering Comparison Guide

## Quick Start

Render training views side-by-side with ground truth:

```bash
python render_train_comparison.py \
    --model_path output/b6b5a0d8-8 \
    --data_path ../data/train/
```

That's it! This will:
1. Load your trained model
2. Render 10 training views
3. Save side-by-side comparisons (Ground Truth | Rendered)

## Output

You'll get PNG files like this:

```
train_comparison/
├── view_0000.png      # Side-by-side: GT | Rendered
├── view_0010.png
├── view_0020.png
└── summary_grid.png   # 2x2 grid of first 4 views
```

Each image shows:
- **Left**: Ground truth training image
- **Right**: Your model's rendering

## Examples

### Compare latest checkpoint (default)
```bash
python render_train_comparison.py \
    --model_path output/b6b5a0d8-8 \
    --data_path ../data/train/
```

### Compare specific iteration
```bash
python render_train_comparison.py \
    --model_path output/b6b5a0d8-8 \
    --data_path ../data/train/ \
    --iteration 7000
```

### Render more views
```bash
python render_train_comparison.py \
    --model_path output/b6b5a0d8-8 \
    --data_path ../data/train/ \
    --num_views 20
```

### Start from different view
```bash
python render_train_comparison.py \
    --model_path output/b6b5a0d8-8 \
    --data_path ../data/train/ \
    --start_idx 50 \
    --num_views 10
```

### Skip views (sample every Nth)
```bash
python render_train_comparison.py \
    --model_path output/b6b5a0d8-8 \
    --data_path ../data/train/ \
    --num_views 10 \
    --skip 30  # Every 30th view
```

### Custom output directory
```bash
python render_train_comparison.py \
    --model_path output/b6b5a0d8-8 \
    --data_path ../data/train/ \
    --output_dir my_comparisons/iter30000
```

## What You'll See

Each output image looks like:

```
┌─────────────────┬─────────────────┐
│                 │                 │
│  Ground Truth   │    Rendered     │
│                 │                 │
│   (Original)    │   (Your Model)  │
│                 │                 │
└─────────────────┴─────────────────┘
```

## Comparing Multiple Models

To compare Adam vs Kalman:

```bash
# Render Adam results
python render_train_comparison.py \
    --model_path output/adam \
    --data_path ../data/train/ \
    --output_dir comparisons/adam

# Render Kalman results
python render_train_comparison.py \
    --model_path output/kalman \
    --data_path ../data/train/ \
    --output_dir comparisons/kalman

# Then open and compare the PNG files side-by-side
```

## Tips

**For quick preview:**
```bash
python render_train_comparison.py \
    --model_path output/model \
    --data_path ../data/train/ \
    --num_views 5
```

**For thorough evaluation:**
```bash
python render_train_comparison.py \
    --model_path output/model \
    --data_path ../data/train/ \
    --num_views 50 \
    --skip 10
```

**To track training progress:**
```bash
# Iteration 7000
python render_train_comparison.py --model_path output/model --iteration 7000 --output_dir progress/iter7k

# Iteration 30000
python render_train_comparison.py --model_path output/model --iteration 30000 --output_dir progress/iter30k

# Compare the two directories
```

## Troubleshooting

**"No checkpoint found"**
- Training needs to complete at least one save iteration
- Checkpoints saved at iterations 7000 and 30000 by default

**"No training cameras found"**
- Make sure `--data_path` points to the dataset directory
- Should contain COLMAP or similar camera data

**Images look wrong**
- Check that model training completed successfully
- Verify the checkpoint iteration exists

## Next Steps

After rendering comparisons:

1. **Visual inspection**: Open PNG files and check quality
2. **Compare methods**: Adam vs Kalman side-by-side
3. **Track progress**: Compare different iterations
4. **Quantitative metrics**: Use `metrics.py` for PSNR/SSIM

---

**That's all!** Just run the script and open the PNG files to see your renderings.
