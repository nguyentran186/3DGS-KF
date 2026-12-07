#!/usr/bin/env python
"""
Quick viewer for rendered comparisons.
Opens a random sample of rendered images.

Usage:
    python view_renders.py --render_dir output/train_original/renders/
"""

import os
import argparse
import random
from PIL import Image

def main():
    parser = argparse.ArgumentParser(description="View rendered comparisons")
    parser.add_argument("--render_dir", type=str, required=True,
                       help="Directory with rendered PNG files")
    parser.add_argument("--num", type=int, default=5,
                       help="Number of random images to view")
    
    args = parser.parse_args()
    
    # Find all PNG files
    png_files = [f for f in os.listdir(args.render_dir) if f.endswith('.png') and not f.startswith('summary')]
    
    if not png_files:
        print(f"No PNG files found in {args.render_dir}")
        return
    
    print(f"Found {len(png_files)} rendered images")
    
    # Sample random images
    sample = random.sample(png_files, min(args.num, len(png_files)))
    
    print(f"\nSample images to view:")
    for png in sample:
        path = os.path.join(args.render_dir, png)
        print(f"  - {path}")
    
    print(f"\nAll images saved in: {args.render_dir}")
    print(f"Open them with your image viewer to compare Ground Truth vs Rendered")

if __name__ == "__main__":
    main()
