#!/usr/bin/env python3
"""
finish_dense.py

1. Looks at ./output/sparse/0 (Your Hint/Cleaned Model).
2. DOES NOT re-calculate features or matching.
3. Immediately runs Undistortion -> Dense Stereo -> Fusion.
"""

import pycolmap
from pathlib import Path
import sys
import shutil

ROOT_DIR = Path(__file__).parent.resolve()
IMAGES_DIR = ROOT_DIR / "images"
OUTPUT_DIR = ROOT_DIR / "output"
SPARSE_DIR = OUTPUT_DIR / "sparse" / "0"
DENSE_DIR = OUTPUT_DIR / "dense"
FINAL_PLY = OUTPUT_DIR / "dense_result.ply"

def run_dense_only():
    print(f"\n{'='*60}\n🚀 Phase 2: Dense Reconstruction Only\n{'='*60}")

    # 1. Validation
    if not SPARSE_DIR.exists():
        print(f"❌ ERROR: No sparse model found at:\n   {SPARSE_DIR}")
        print("   I need the .bin files (cameras, images, points3D) to proceed.")
        return

    # 2. Check for .bin files specifically
    if not (SPARSE_DIR / "cameras.bin").exists():
        print("❌ ERROR: 'cameras.bin' missing in sparse folder.")
        print("   If you saved from COLMAP GUI, make sure you saved as BIN, not TXT.")
        return

    print(f"✅ Found Sparse Model (The Hint).")
    
    # 3. Clean up old dense attempts to ensure your new cleaned model is used
    if DENSE_DIR.exists():
        print("🧹 Clearing old dense data to ensure fresh run...")
        shutil.rmtree(DENSE_DIR)
    DENSE_DIR.mkdir(exist_ok=True)

    device = pycolmap.Device.cuda

    # 4. Undistortion (Projects your cleaned sparse points to the workspace)
    print(f"\n🔹 Step 1: Undistorting Images based on your Sparse Model...")
    pycolmap.undistort_images(str(DENSE_DIR), str(SPARSE_DIR), str(IMAGES_DIR))

    # 5. Patch Match Stereo
    print(f"\n🔹 Step 2: Dense Reconstruction (Patch Match)...")
    mvs_opts = pycolmap.PatchMatchOptions()
    mvs_opts.gpu_index = "0"
    mvs_opts.window_radius = 7
    mvs_opts.num_iterations = 5
    mvs_opts.geom_consistency = True # Now we CAN use this because you cleaned the model!
    
    pycolmap.patch_match_stereo(str(DENSE_DIR), options=mvs_opts)

    # 6. Fusion
    print(f"\n🔹 Step 3: Fusing to PLY...")
    fusion_opts = pycolmap.StereoFusionOptions()
    fusion_opts.min_num_pixels = 3
    
    pycolmap.stereo_fusion(str(FINAL_PLY), str(DENSE_DIR), options=fusion_opts)

    if FINAL_PLY.exists():
        print(f"\n🎉 SUCCESS! Generated Dense Model based on your cleaned hint.")
        print(f"📂 Output: {FINAL_PLY}")
    else:
        print("\n❌ Failed to generate PLY.")

if __name__ == "__main__":
    run_dense_only()