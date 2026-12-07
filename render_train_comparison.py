#!/usr/bin/env python
"""
Simple script to render training views and display side-by-side with ground truth.

Usage:
    python render_train_comparison.py --model_path output/model --data_path ../data/train/
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image
from scene import Scene, GaussianModel
from gaussian_renderer import render
from argparse import Namespace
from arguments import ModelParams
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Render training views side-by-side with ground truth")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to trained model output directory")
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to original dataset")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="Output directory (default: renders/ inside model_path)")
    parser.add_argument("--iteration", type=int, default=None,
                       help="Checkpoint iteration (default: latest)")
    parser.add_argument("--num_views", type=int, default=-1,
                       help="Number of training views to render (-1 = all)")
    parser.add_argument("--start_idx", type=int, default=0,
                       help="Starting view index")
    parser.add_argument("--skip", type=int, default=1,
                       help="Skip between views (1 = consecutive, 10 = every 10th)")
    
    args = parser.parse_args()
    
    # Set output directory inside model_path if not specified
    if args.output_dir is None:
        args.output_dir = os.path.join(args.model_path, "renders")
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Loading model from {args.model_path}...")
    
    # Find latest checkpoint
    if args.iteration is None:
        # Check for point_cloud/iteration_X format (newer)
        point_cloud_dir = os.path.join(args.model_path, "point_cloud")
        if os.path.exists(point_cloud_dir):
            iterations = []
            for item in os.listdir(point_cloud_dir):
                if item.startswith("iteration_"):
                    try:
                        iter_num = int(item.split("_")[1])
                        iterations.append(iter_num)
                    except:
                        pass
            if iterations:
                iterations.sort()
                args.iteration = iterations[-1]
                print(f"Using checkpoint: iteration {args.iteration}")
            else:
                print("No checkpoint found, using initial point cloud")
        else:
            # Check for old chkpnt format
            chkpts = [f for f in os.listdir(args.model_path) if f.startswith('chkpnt') and f.endswith('.pth')]
            if chkpts:
                chkpts.sort(key=lambda x: int(x.split('chkpnt')[1].split('.pth')[0]))
                args.iteration = int(chkpts[-1].split('chkpnt')[1].split('.pth')[0])
                print(f"Using checkpoint: iteration {args.iteration}")
            elif os.path.exists(os.path.join(args.model_path, "point_cloud.ply")):
                print("Found point_cloud.ply")
            else:
                print("No checkpoint found, using initial point cloud")
    
    # Create mock args for Scene
    mock_args = Namespace(
        model_path=args.model_path,
        source_path=args.data_path,
        images="images",
        depths="",
        eval=False,
        train_test_exp=False,
        white_background=False,
        data_device="cuda",
        resolution=-1  # Full resolution
    )
    
    # Load model
    gaussians = GaussianModel(sh_degree=3)
    
    if args.iteration:
        print(f"Loading trained model at iteration {args.iteration}")
        scene = Scene(mock_args, gaussians, load_iteration=args.iteration, shuffle=False)
    else:
        print("Loading from initial point cloud")
        scene = Scene(mock_args, gaussians, load_iteration=None, shuffle=False)
    
    print(f"Loaded {gaussians.get_xyz.shape[0]} Gaussians")
    
    # Setup rendering
    bg_color = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
    pipe = Namespace(
        convert_SHs_python=False,
        compute_cov3D_python=False,
        debug=False,
        antialiasing=False
    )
    
    # Get training cameras
    train_cameras = scene.getTrainCameras()
    print(f"Found {len(train_cameras)} training cameras")
    
    # Select views to render
    if args.num_views == -1:
        # Render all views
        view_indices = range(args.start_idx, len(train_cameras), args.skip)
        print(f"\nRendering ALL {len(view_indices)} views...")
    else:
        view_indices = range(args.start_idx, min(args.start_idx + args.num_views * args.skip, len(train_cameras)), args.skip)
        print(f"\nRendering {len(view_indices)} views (indices: {list(view_indices)})")
    
    # Render each view
    for idx, view_idx in enumerate(tqdm(view_indices, desc="Rendering")):
        camera = train_cameras[view_idx]
        view_name = camera.image_name if hasattr(camera, 'image_name') else f"view_{view_idx:04d}"
        
        # Get ground truth
        if hasattr(camera, 'original_image'):
            gt_image = camera.original_image.cuda()
        else:
            continue
        
        # Render
        with torch.no_grad():
            render_pkg = render(camera, gaussians, pipe, bg_color)
            rendered_image = render_pkg["render"]
        
        # Convert to numpy
        gt_np = (gt_image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        rendered_np = (rendered_image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        
        # Create side-by-side
        h, w = gt_np.shape[:2]
        side_by_side = np.zeros((h, w * 2, 3), dtype=np.uint8)
        side_by_side[:, :w] = gt_np
        side_by_side[:, w:] = rendered_np
        
        # Add labels
        import cv2
        cv2.putText(side_by_side, "Ground Truth", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(side_by_side, "Rendered", (w + 10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Save
        output_path = os.path.join(args.output_dir, f"{view_name}.png")
        Image.fromarray(side_by_side).save(output_path)
    
    # Create summary grid (only for small numbers of views)
    if 2 <= len(view_indices) <= 20:
        print("\nCreating summary grid...")
        grid_images = []
        for view_idx in list(view_indices)[:4]:
            camera = train_cameras[view_idx]
            view_name = camera.image_name if hasattr(camera, 'image_name') else f"view_{view_idx:04d}"
            
            path = os.path.join(args.output_dir, f"{view_name}.png")
            if os.path.exists(path):
                img = np.array(Image.open(path))
                grid_images.append(img)
        
        if len(grid_images) >= 2:
            # Create 2x2 grid
            if len(grid_images) == 2:
                grid = np.vstack(grid_images)
            elif len(grid_images) == 3:
                grid = np.vstack([np.hstack(grid_images[:2]), 
                                np.hstack([grid_images[2], np.zeros_like(grid_images[0])])])
            else:  # 4 or more
                grid = np.vstack([np.hstack(grid_images[:2]), 
                                np.hstack(grid_images[2:4])])
            
            grid_path = os.path.join(args.output_dir, "summary_grid.png")
            Image.fromarray(grid).save(grid_path)
    
    print(f"\n✓ Done! Rendered {len(view_indices)} views to: {args.output_dir}/")


if __name__ == "__main__":
    main()
