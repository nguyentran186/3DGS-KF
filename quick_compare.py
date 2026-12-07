#!/usr/bin/env python
"""
Quick comparison script for rendered vs ground truth images.

Usage:
    python quick_compare.py --model_path output/b6b5a0d8-8 --data_path ../data/train/
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image
from scene import Scene, GaussianModel
from gaussian_renderer import render
from utils.image_utils import psnr
from utils.loss_utils import ssim
from argparse import Namespace


def main():
    parser = argparse.ArgumentParser(description="Quick rendering comparison")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to trained model output directory")
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to original dataset")
    parser.add_argument("--output_dir", type=str, default="render_comparison",
                       help="Output directory")
    parser.add_argument("--view_idx", type=int, default=0,
                       help="Which view to compare (0 = first view)")
    parser.add_argument("--iteration", type=int, default=None,
                       help="Checkpoint iteration (default: latest)")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Loading model from {args.model_path}...")
    
    # Find latest checkpoint
    if args.iteration is None:
        chkpts = [f for f in os.listdir(args.model_path) if f.startswith('chkpnt') and f.endswith('.pth')]
        if chkpts:
            chkpts.sort(key=lambda x: int(x.split('chkpnt')[1].split('.pth')[0]))
            args.iteration = int(chkpts[-1].split('chkpnt')[1].split('.pth')[0])
            print(f"Using checkpoint: {chkpts[-1]} (iteration {args.iteration})")
        else:
            print("No checkpoint found, using initial point cloud")
    
    # Load model
    gaussians = GaussianModel(sh_degree=3)
    try:
        scene = Scene(None, gaussians, load_iteration=args.iteration, model_path=args.model_path)
    except:
        # Fallback: try loading without iteration
        scene = Scene(None, gaussians, model_path=args.model_path)
    
    print(f"Loaded {gaussians.get_xyz.shape[0]} Gaussians")
    
    # Setup rendering
    bg_color = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
    pipe = Namespace(
        convert_SHs_python=False,
        compute_cov3D_python=False,
        debug=False,
        antialiasing=False
    )
    
    # Get cameras
    train_cameras = scene.getTrainCameras()
    if len(train_cameras) == 0:
        print("No cameras found!")
        return
    
    # Select view
    view_idx = args.view_idx % len(train_cameras)
    camera = train_cameras[view_idx]
    print(f"\nUsing view {view_idx}/{len(train_cameras)}: {camera.image_name}")
    
    # Get ground truth
    if hasattr(camera, 'original_image'):
        gt_image = camera.original_image.cuda()
        print(f"Ground truth shape: {gt_image.shape}")
    else:
        print("No ground truth available for this view")
        gt_image = None
    
    # Render
    print("\nRendering...")
    with torch.no_grad():
        render_pkg = render(camera, gaussians, pipe, bg_color)
        rendered_image = render_pkg["render"]
    
    print(f"Rendered shape: {rendered_image.shape}")
    
    # Calculate metrics
    if gt_image is not None:
        psnr_val = psnr(rendered_image, gt_image).mean().item()
        ssim_val = ssim(rendered_image.unsqueeze(0), gt_image.unsqueeze(0)).mean().item()
        print(f"\nMetrics:")
        print(f"  PSNR: {psnr_val:.2f} dB")
        print(f"  SSIM: {ssim_val:.4f}")
    
    # Save images
    rendered_np = (rendered_image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(rendered_np).save(os.path.join(args.output_dir, "rendered.png"))
    print(f"\nSaved rendered image to {args.output_dir}/rendered.png")
    
    if gt_image is not None:
        gt_np = (gt_image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(gt_np).save(os.path.join(args.output_dir, "ground_truth.png"))
        print(f"Saved ground truth to {args.output_dir}/ground_truth.png")
        
        # Create side-by-side comparison
        error = np.abs(rendered_np.astype(float) - gt_np.astype(float))
        error = (error / error.max() * 255).astype(np.uint8)
        error_colored = cv2.applyColorMap(error, cv2.COLORMAP_JET)
        
        comparison = np.hstack([gt_np, rendered_np, error_colored])
        Image.fromarray(comparison).save(os.path.join(args.output_dir, "comparison.png"))
        print(f"Saved comparison to {args.output_dir}/comparison.png")
    
    print("\nDone!")


if __name__ == "__main__":
    import cv2
    main()
