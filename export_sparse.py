#!/usr/bin/env python3
"""
export_sparse.py

Run this if the "Dense" pipeline fails. 
It takes the valid Sparse Reconstruction (Step 3) and converts it 
directly to a .PLY file you can open in Blender/MeshLab.
"""

import pycolmap
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).parent.resolve()
SPARSE_DIR = ROOT_DIR / "output" / "sparse" / "0"
OUTPUT_PLY = ROOT_DIR / "sparse_model.ply"

def export_sparse_ply():
    print(f"📂 Looking for sparse model in: {SPARSE_DIR}")

    if not SPARSE_DIR.exists():
        print("❌ No sparse model found. Did Step 3 fail?")
        return

    # Load the reconstruction from the binary files
    try:
        rec = pycolmap.Reconstruction(str(SPARSE_DIR))
        print(f"✅ Loaded reconstruction: {rec.num_points3D()} points, {rec.num_reg_images()} cameras.")
    except Exception as e:
        print(f"❌ Failed to load reconstruction: {e}")
        return

    if rec.num_points3D() == 0:
        print("❌ Reconstruction loaded, but it has 0 points.")
        return

    print(f"💾 Writing to {OUTPUT_PLY}...")

    with open(OUTPUT_PLY, "w") as f:
        # Write PLY Header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {rec.num_points3D()}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        # Write Points
        count = 0
        for p3d in rec.points3D.values():
            xyz = p3d.xyz
            rgb = p3d.color
            f.write(f"{xyz[0]} {xyz[1]} {xyz[2]} {int(rgb[0])} {int(rgb[1])} {int(rgb[2])}\n")
            count += 1

    print(f"🎉 Success! Saved 'sparse_model.ply' with {count} points.")

if __name__ == "__main__":
    export_sparse_ply()