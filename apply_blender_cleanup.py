#!/usr/bin/env python3
"""
apply_blender_cleanup.py

1. Reads 'sparse_model.ply' (Robustly parses Blender Binary/ASCII).
2. Reads './output/sparse/0' (COLMAP data).
3. Uses a KD-Tree to find which COLMAP points still exist in the Blender file.
4. Deletes removed points and saves back to disk.
"""

import pycolmap
import numpy as np
from pathlib import Path
import sys

# Try to import scipy for KD-Tree (Fast 3D search)
try:
    from scipy.spatial import cKDTree
except ImportError:
    print("❌ Error: Scipy is required for this script.")
    print("   Please run: pip install scipy")
    sys.exit(1)

# --- CONFIGURATION ---
ROOT_DIR = Path(__file__).parent.resolve()
PLY_PATH = ROOT_DIR / "sparse_model.ply"
COLMAP_DIR = ROOT_DIR / "output" / "sparse" / "0"

# How close a COLMAP point must be to a Blender point to be kept.
# 0.001 is usually safe for COLMAP's unitless scale.
# If your model deletes too much, increase this. If it keeps outliers, decrease it.
MATCH_TOLERANCE = 1e-4 

def read_ply_data(path):
    """
    Reads a PLY file (ASCII or Binary) into a clean Nx3 Numpy array of XYZ coordinates.
    This handles variable header formats dynamically.
    """
    print(f"📖 Parsing Blender file: {path.name}...")
    
    with open(path, 'rb') as f:
        # 1. Parse Header
        header_lines = []
        while True:
            line = f.readline()
            header_lines.append(line)
            if line.strip() == b"end_header":
                break
        
        # Decode header to find format and properties
        header_text = [l.decode('ascii').strip() for l in header_lines]
        
        is_binary = "format binary_little_endian" in header_text[0] or "format binary_little_endian" in header_text[1]
        vertex_count = 0
        properties = []
        
        # Find vertex element and its properties
        in_vertex = False
        for line in header_text:
            if line.startswith("element vertex"):
                vertex_count = int(line.split()[-1])
                in_vertex = True
            elif line.startswith("element") and not line.startswith("element vertex"):
                in_vertex = False
            elif line.startswith("property") and in_vertex:
                # e.g. "property float x" -> (name, type)
                parts = line.split()
                properties.append((parts[-1], parts[1]))

        print(f"   -> Format: {'Binary' if is_binary else 'ASCII'}")
        print(f"   -> Vertices: {vertex_count}")

        # 2. Read Data
        if is_binary:
            # Construct a numpy dtype based on header properties
            # Map PLY types to Numpy types
            type_map = {
                'float': 'f4', 'float32': 'f4', 'double': 'f8',
                'uchar': 'u1', 'uint8': 'u1', 'char': 'i1', 'int': 'i4'
            }
            
            dtype_list = []
            for name, ptype in properties:
                dtype_list.append((name, type_map.get(ptype, 'f4')))
            
            # Read the entire binary blob efficiently
            vertex_data = np.frombuffer(f.read(), dtype=dtype_list, count=vertex_count)
            
            # Extract just X, Y, Z
            coords = np.vstack([vertex_data['x'], vertex_data['y'], vertex_data['z']]).T
            
        else:
            # ASCII Fallback
            # We assume standard order x,y,z usually, but let's be safe and re-read with numpy
            # This is slower but robust for ASCII
            raw_data = np.loadtxt(path, skiprows=len(header_lines), max_rows=vertex_count)
            # Find indices of x, y, z
            prop_names = [p[0] for p in properties]
            idx_x = prop_names.index('x')
            idx_y = prop_names.index('y')
            idx_z = prop_names.index('z')
            coords = raw_data[:, [idx_x, idx_y, idx_z]]

    return coords.astype(np.float64)

def patch_colmap():
    # --- Checks ---
    if not PLY_PATH.exists():
        print(f"❌ ERROR: {PLY_PATH} not found.")
        return
    if not COLMAP_DIR.exists():
        print(f"❌ ERROR: COLMAP directory {COLMAP_DIR} not found.")
        return

    # --- Step 1: Load Blender Point Cloud ---
    try:
        blender_points = read_ply_data(PLY_PATH)
    except Exception as e:
        print(f"❌ Failed to read PLY: {e}")
        return

    if len(blender_points) == 0:
        print("❌ Loaded 0 points from PLY.")
        return

    # --- Step 2: Load COLMAP Reconstruction ---
    print(f"📖 Loading internal COLMAP database...")
    rec = pycolmap.Reconstruction(str(COLMAP_DIR))
    
    # Extract COLMAP point coordinates and IDs
    colmap_ids = []
    colmap_coords = []
    
    for p_id, p3d in rec.points3D.items():
        colmap_ids.append(p_id)
        colmap_coords.append(p3d.xyz)
    
    colmap_coords = np.array(colmap_coords)
    initial_count = len(colmap_ids)
    
    print(f"   -> COLMAP has {initial_count} points.")
    print(f"   -> Blender file has {len(blender_points)} points.")

    # --- Step 3: KD-Tree Matching (The Robust Part) ---
    print("🌳 Building KD-Tree...")
    # We build the tree from the BLENDER points (the target truth)
    tree = cKDTree(blender_points)

    print(f"🔍 Querying points (Tolerance: {MATCH_TOLERANCE})...")
    # For every point in COLMAP, find distance to nearest point in Blender
    distances, _ = tree.query(colmap_coords, k=1)

    # If distance > Tolerance, it means the point was DELETED in Blender
    # (because it's too far away from any valid point)
    mask_to_delete = distances > MATCH_TOLERANCE
    
    # Get IDs to delete
    ids_to_delete = [colmap_ids[i] for i in range(len(colmap_ids)) if mask_to_delete[i]]

    # --- Safety Check ---
    delete_count = len(ids_to_delete)
    percentage = (delete_count / initial_count) * 100
    
    print(f"✂️  Identified {delete_count} points to delete ({percentage:.1f}%).")

    if delete_count == initial_count:
        print("⚠️  WARNING: This would delete 100% of your points!")
        print("   -> Did you move the object in Blender?")
        print("   -> Aborting to save your data.")
        return

    if delete_count == 0:
        print("⚠️  No points marked for deletion. Did you save the changes in Blender?")
        return

    # --- Step 4: Execute Deletion ---
    print("💾 Updating COLMAP database...")
    for p_id in ids_to_delete:
        rec.delete_point3D(p_id)

    rec.write(str(COLMAP_DIR))
    
    print(f"\n{'='*60}")
    print(f"🎉 DONE! Model cleaned.")
    print(f"   Original: {initial_count}")
    print(f"   Final:    {rec.num_points3D()}")
    print(f"👉 Now run: python finish_dense.py")
    print(f"{'='*60}")

if __name__ == "__main__":
    patch_colmap()