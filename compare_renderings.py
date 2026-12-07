#!/usr/bin/env python
"""
Compare renderings from different 3DGS models and ground truth images.

This script renders views from multiple trained models and compares them with
ground truth images, displaying PSNR/SSIM metrics and saving comparison images.

Usage:
    python compare_renderings.py \
        --models output/adam output/kalman \
        --data_path ../data/train/ \
        --output_dir comparisons/
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from scene import Scene, GaussianModel
from gaussian_renderer import render
from utils.image_utils import psnr
from argparse import Namespace
import cv2


def load_model(model_path, iteration=None):
    """Load a trained Gaussian model from checkpoint."""
    if iteration is None:
        # Find latest checkpoint
        chkpts = [f for f in os.listdir(model_path) if f.startswith('chkpnt') and f.endswith('.pth')]
        if chkpts:
            chkpts.sort(key=lambda x: int(x.split('chkpnt')[1].split('.pth')[0]))
            iteration = int(chkpts[-1].split('chkpnt')[1].split('.pth')[0])
            print(f"Loading latest checkpoint: {chkpts[-1]} (iteration {iteration})")
        else:
            # Try to load point cloud
            ply_file = os.path.join(model_path, 'point_cloud.ply')
            if os.path.exists(ply_file):
                print(f"Loading point cloud: {ply_file}")
            else:
                raise FileNotFoundError(f"No checkpoint or point cloud found in {model_path}")
    
    # Load model
    gaussians = GaussianModel(sh_degree=3)
    scene = Scene(None, gaussians, load_iteration=iteration, model_path=model_path)
    return gaussians, scene


def render_view(gaussians, camera, pipe, bg_color):
    """Render a single view."""
    with torch.no_grad():
        render_pkg = render(camera, gaussians, pipe, bg_color)
        rendered_image = render_pkg["render"]
    return rendered_image


def calculate_metrics(rendered, gt):
    """Calculate PSNR and SSIM between rendered and ground truth."""
    # PSNR
    psnr_val = psnr(rendered, gt).mean().double()
    
    # SSIM (simple implementation)
    from utils.loss_utils import ssim
    ssim_val = ssim(rendered.unsqueeze(0), gt.unsqueeze(0)).mean().double()
    
    return psnr_val.item(), ssim_val.item()


def create_comparison_image(rendered, gt, psnr_val, ssim_val):
    """Create a side-by-side comparison image with metrics."""
    # Convert to numpy
    rendered_np = rendered.permute(1, 2, 0).cpu().numpy()
    gt_np = gt.permute(1, 2, 0).cpu().numpy()
    
    # Scale to 0-255
    rendered_np = (rendered_np * 255).astype(np.uint8)
    gt_np = (gt_np * 255).astype(np.uint8)
    
    # Create error map
    error = np.abs(rendered_np.astype(float) - gt_np.astype(float))
    error = (error / error.max() * 255).astype(np.uint8)
    error_colored = cv2.applyColorMap(error, cv2.COLORMAP_JET)
    
    # Add metrics text to error map
    text = f"PSNR: {psnr_val:.2f} dB\nSSIM: {ssim_val:.4f}"
    cv2.putText(error_colored, text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Stack horizontally
    comparison = np.hstack([gt_np, rendered_np, error_colored])
    
    return comparison


def main():
    parser = argparse.ArgumentParser(description="Compare 3DGS renderings")
    parser.add_argument("--models", nargs="+", required=True, 
                       help="Paths to trained model directories")
    parser.add_argument("--model_names", nargs="+", default=None,
                       help="Names for each model (default: directory names)")
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to original dataset")
    parser.add_argument("--output_dir", type=str, default="comparisons",
                       help="Output directory for comparison images")
    parser.add_argument("--iteration", type=int, default=None,
                       help="Checkpoint iteration to load (default: latest)")
    parser.add_argument("--num_views", type=int, default=10,
                       help="Number of views to compare")
    parser.add_argument("--resolution", type=float, default=1.0,
                       help="Resolution scale factor")
    parser.add_argument("--skip_gt", action="store_true",
                       help="Skip ground truth comparison")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup
    bg_color = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
    pipe = Namespace(
        convert_SHs_python=False,
        compute_cov3D_python=False,
        debug=False,
        antialiasing=False
    )
    
    # Load models
    print(f"Loading {len(args.models)} models...")
    models = {}
    for model_path in args.models:
        model_name = os.path.basename(model_path)
        if args.model_names and len(args.model_names) == len(args.models):
            model_name = args.model_names[args.models.index(model_path)]
        
        print(f"  Loading {model_name} from {model_path}...")
        try:
            gaussians, scene = load_model(model_path, args.iteration)
            models[model_name] = {
                'gaussians': gaussians,
                'scene': scene,
                'path': model_path
            }
            print(f"    ✓ Loaded {gaussians.get_xyz.shape[0]} Gaussians")
        except Exception as e:
            print(f"    ✗ Failed to load: {e}")
    
    if not models:
        print("No models loaded. Exiting.")
        return
    
    # Load ground truth if available
    gt_cameras = None
    if not args.skip_gt:
        try:
            print("\nLoading ground truth cameras...")
            # Create a temporary scene to load cameras
            temp_gaussians = GaussianModel(sh_degree=3)
            temp_scene = Scene(None, temp_gaussians, load_iteration=None, 
                              model_path=args.data_path, llffhold=8)
            gt_cameras = temp_scene.getTrainCameras()
            print(f"  ✓ Loaded {len(gt_cameras)} ground truth cameras")
        except Exception as e:
            print(f"  ✗ Could not load ground truth: {e}")
            args.skip_gt = True
    
    # Select cameras to compare
    if gt_cameras:
        # Sample cameras evenly
        step = max(1, len(gt_cameras) // args.num_views)
        cameras_to_compare = gt_cameras[::step][:args.num_views]
    else:
        # Use cameras from first model
        first_model = list(models.values())[0]
        cameras_to_compare = first_model['scene'].getTrainCameras()[::step][:args.num_views]
    
    print(f"\nComparing {len(cameras_to_compare)} views...")
    
    # Render and compare
    results = {}
    for cam_idx, camera in enumerate(tqdm(cameras_to_compare, desc="Rendering")):
        cam_name = camera.image_name if hasattr(camera, 'image_name') else f"view_{cam_idx}"
        results[cam_name] = {'camera': camera, 'renders': {}, 'metrics': {}}
        
        # Get ground truth
        if not args.skip_gt and hasattr(camera, 'original_image'):
            gt_image = camera.original_image.cuda()
            results[cam_name]['gt'] = gt_image
        
        # Render each model
        for model_name, model_data in models.items():
            gaussians = model_data['gaussians']
            
            rendered = render_view(gaussians, camera, pipe, bg_color)
            results[cam_name]['renders'][model_name] = rendered
            
            # Calculate metrics vs ground truth
            if not args.skip_gt and hasattr(camera, 'original_image'):
                gt_image = camera.original_image.cuda()
                psnr_val, ssim_val = calculate_metrics(rendered, gt_image)
                results[cam_name]['metrics'][model_name] = {
                    'psnr': psnr_val,
                    'ssim': ssim_val
                }
    
    # Save comparison images
    print("\nSaving comparison images...")
    for cam_name, cam_data in results.items():
        # Create comparison grid
        gt_image = cam_data.get('gt', None)
        
        for model_name, rendered in cam_data['renders'].items():
            metrics = cam_data['metrics'].get(model_name, {})
            
            # Create side-by-side comparison
            if gt_image is not None:
                comparison = create_comparison_image(
                    rendered, gt_image,
                    metrics.get('psnr', 0),
                    metrics.get('ssim', 0)
                )
                
                # Save
                output_path = os.path.join(args.output_dir, f"{cam_name}_{model_name}.png")
                Image.fromarray(comparison).save(output_path)
    
    # Print summary table
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    
    if not args.skip_gt:
        print(f"\n{'Model':<20} {'Avg PSNR (dB)':<15} {'Avg SSIM':<10}")
        print("-" * 45)
        
        for model_name in models.keys():
            psnr_vals = [cam_data['metrics'][model_name]['psnr'] 
                        for cam_data in results.values() 
                        if model_name in cam_data['metrics']]
            ssim_vals = [cam_data['metrics'][model_name]['ssim'] 
                        for cam_data in results.values() 
                        if model_name in cam_data['metrics']]
            
            if psnr_vals:
                avg_psnr = np.mean(psnr_vals)
                avg_ssim = np.mean(ssim_vals)
                print(f"{model_name:<20} {avg_psnr:<15.2f} {avg_ssim:<10.4f}")
    
    print("\n" + "="*80)
    print(f"Comparison images saved to: {args.output_dir}/")
    print("="*80)


if __name__ == "__main__":
    main()
