#!/usr/bin/env python3
"""
robust_photogrammetry.py (Fixed V11)

- Input: Video frames or high-overlap images.
- Strategy: Tries for High-Quality Dense Geometry.
- Safety: If Dense fails, AUTOMATICALLY exports the Sparse Point Cloud.
- Output: 'dense_result.ply' (Best) OR 'sparse_result.ply' (Fallback).
"""

import pycolmap
from pathlib import Path
import sys
import shutil

# --- CONFIGURATION ---
ROOT_DIR = Path(__file__).parent.resolve()
INPUT_IMAGES_DIR = ROOT_DIR / "images"
OUTPUT_DIR = ROOT_DIR / "output"

DENSE_PLY_NAME = "dense_result.ply"
SPARSE_PLY_NAME = "sparse_result.ply"

def check_environment():
    print(f"\n{'='*60}\n🚀 Auto-Photogrammetry (Video/High-Overlap Mode)\n{'='*60}")
    
    if not INPUT_IMAGES_DIR.exists():
        print(f"❌ ERROR: Input folder not found: {INPUT_IMAGES_DIR}")
        return False
    
    num_images = len(list(INPUT_IMAGES_DIR.glob("*.*")))
    print(f"✅ Found {num_images} images.")

    if not pycolmap.has_cuda:
        print("❌ FATAL: No CUDA GPU detected.")
        return False
    
    return True

def export_sparse_fallback(sparse_path, output_path):
    """Helper function to export sparse model if dense fails."""
    print(f"\n🔸 Dense generation failed. Exporting Sparse Model as fallback...")
    try:
        rec = pycolmap.Reconstruction(str(sparse_path))
        if rec.num_points3D() == 0: return False

        with open(output_path, "w") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {rec.num_points3D()}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            for p3d in rec.points3D.values():
                xyz, rgb = p3d.xyz, p3d.color
                f.write(f"{xyz[0]} {xyz[1]} {xyz[2]} {int(rgb[0])} {int(rgb[1])} {int(rgb[2])}\n")
        return True
    except Exception as e:
        print(f"   Error exporting sparse: {e}")
        return False

def run_pipeline():
    OUTPUT_DIR.mkdir(exist_ok=True)
    database_path = OUTPUT_DIR / "database.db"
    sparse_dir = OUTPUT_DIR / "sparse"
    dense_dir = OUTPUT_DIR / "dense"
    
    sparse_dir.mkdir(exist_ok=True)
    device = pycolmap.Device.cuda

    # --- 1. Feature Extraction ---
    print(f"\n🔹 Step 1: Extracting Features...")
    if not database_path.exists():
        pycolmap.extract_features(str(database_path), str(INPUT_IMAGES_DIR), device=device)
    else:
        print("   (Database exists, skipping)")

    # --- 2. Matching ---
    print(f"\n🔹 Step 2: Matching Features...")
    # Exhaustive is safer even for video, unless you have >1000 frames.
    pycolmap.match_exhaustive(str(database_path), device=device)

    # --- 3. Sparse Reconstruction ---
    print(f"\n🔹 Step 3: Sparse Reconstruction...")
    
    # Validation check for existing sparse model
    if (sparse_dir / "0" / "cameras.bin").exists():
        try:
            rec = pycolmap.Reconstruction(str(sparse_dir / "0"))
            if rec.num_reg_images() < 2:
                shutil.rmtree(sparse_dir); sparse_dir.mkdir(exist_ok=True)
        except:
            shutil.rmtree(sparse_dir); sparse_dir.mkdir(exist_ok=True)
    
    if not (sparse_dir / "0" / "cameras.bin").exists():
        # Standard robust settings
        maps = pycolmap.incremental_mapping(str(database_path), str(INPUT_IMAGES_DIR), str(sparse_dir))
        if not maps:
            print("❌ FATAL: Reconstruction failed.")
            return None
    else:
        print("   (Valid sparse model exists, skipping)")

    # --- 4. Undistortion (The "Sparse Hint") ---
    print(f"\n🔹 Step 4: Undistortion (Projecting Sparse to Dense)...")
    
    # Nuclear cleanup if previous dense run failed
    dense_ply_path = OUTPUT_DIR / DENSE_PLY_NAME
    if dense_dir.exists() and not dense_ply_path.exists():
        print("   ⚠️ Cleaning up partial dense workspace...")
        shutil.rmtree(dense_dir)
    
    dense_dir.mkdir(exist_ok=True)

    if not (dense_dir / "images").exists():
        pycolmap.undistort_images(str(dense_dir), str(sparse_dir / "0"), str(INPUT_IMAGES_DIR))

    # --- 5. Dense Reconstruction ---
    print(f"\n🔹 Step 5: Dense Reconstruction (High Quality)...")
    
    mvs_opts = pycolmap.PatchMatchOptions()
    mvs_opts.gpu_index = "0"
    mvs_opts.window_radius = 7      # Good detail
    mvs_opts.num_iterations = 5
    mvs_opts.geom_consistency = True # Enabled for Video/High-Overlap!
    mvs_opts.filter = True

    if not (dense_dir / "stereo" / "depth_maps").exists():
        pycolmap.patch_match_stereo(str(dense_dir), options=mvs_opts)
    else:
        print("   (Depth maps exist, skipping)")

    # --- 6. Fusion ---
    print(f"\n🔹 Step 6: Fusing Dense Cloud...")
    
    fusion_opts = pycolmap.StereoFusionOptions()
    fusion_opts.min_num_pixels = 3 # Keep robust points
    
    if dense_ply_path.exists(): dense_ply_path.unlink()

    pycolmap.stereo_fusion(str(dense_ply_path), str(dense_dir), options=fusion_opts)

    # --- RESULT CHECK LOGIC ---
    if dense_ply_path.exists() and dense_ply_path.stat().st_size > 1024:
        return dense_ply_path
    else:
        # AUTOMATIC FALLBACK TO SPARSE
        sparse_ply_path = OUTPUT_DIR / SPARSE_PLY_NAME
        success = export_sparse_fallback(sparse_dir / "0", sparse_ply_path)
        return sparse_ply_path if success else None

def main():
    if not check_environment(): sys.exit(1)
        
    final_model = run_pipeline()
    
    print(f"\n{'='*60}")
    if final_model and final_model.name == DENSE_PLY_NAME:
        print(f"🎉 SUCCESS! High-Quality Dense Model Created.")
        print(f"📂 Output: {final_model}")
    elif final_model and final_model.name == SPARSE_PLY_NAME:
        print(f"⚠️  DENSE FAILED. (Not enough depth info)")
        print(f"✅ Auto-Fallback: Exported Sparse Model instead.")
        print(f"📂 Output: {final_model}")
        print(f"   This cloud is lighter but accurate.")
    else:
        print("❌ FATAL: Could not generate any 3D model.")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()