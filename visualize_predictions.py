#!/usr/bin/env python3
"""
Visualize predicted landmarks on 3D mesh models.
This script loads a 3D mesh file and overlays predicted landmarks as blue spheres.
"""

import argparse
import os
import sys
from utils3d import Utils3D
from utils3d import Render3D


def read_landmarks_from_txt(file_path):
    """
    Read landmark coordinates from a text file.
    Expected format: X Y Z (space-separated, one point per line)
    Returns: list of (x, y, z) tuples
    """
    landmarks = []
    try:
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    landmarks.append((x, y, z))
    except Exception as e:
        print(f"Error reading landmarks file: {e}")
        sys.exit(1)
    return landmarks


def visualize_mesh_with_landmarks(mesh_file, landmarks_file):
    """
    Visualize a 3D mesh with predicted landmarks overlaid as spheres.
    
    Args:
        mesh_file: Path to the 3D mesh file (.ply, .obj, .vtk, etc.)
        landmarks_file: Path to the landmarks text file (X Y Z format)
    """
    if not os.path.exists(mesh_file):
        print(f"Error: Mesh file not found: {mesh_file}")
        sys.exit(1)
    
    if not os.path.exists(landmarks_file):
        print(f"Error: Landmarks file not found: {landmarks_file}")
        sys.exit(1)
    
    print(f"Loading mesh: {mesh_file}")
    print(f"Loading landmarks: {landmarks_file}")
    
    # Read landmarks
    landmarks = read_landmarks_from_txt(landmarks_file)
    print(f"Loaded {len(landmarks)} landmarks")
    
    # Visualize
    print("\nOpening 3D viewer...")
    print("Controls:")
    print("  - Left mouse: Rotate")
    print("  - Middle mouse: Pan")
    print("  - Right mouse / Scroll: Zoom")
    print("  - Close window to exit")
    print()
    
    Render3D.visualise_mesh_and_landmarks(mesh_file, landmarks)


def main():
    parser = argparse.ArgumentParser(
        description='Visualize predicted landmarks on 3D mesh',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visualize predicted landmarks on class3_F8 mesh
  python visualize_predictions.py -m testing/class3_F8.ply -l testing/class3_F8_predicted_landmarks.txt
  
  # Visualize predicted landmarks on class3_M10 mesh
  python visualize_predictions.py -m testing/class3_M10.ply -l testing/class3_M10_predicted_landmarks.txt
        """
    )
    
    parser.add_argument('-m', '--mesh', required=True, type=str,
                        help='Path to 3D mesh file (.ply, .obj, .vtk, .stl, etc.)')
    parser.add_argument('-l', '--landmarks', required=True, type=str,
                        help='Path to landmarks text file (X Y Z format)')
    
    args = parser.parse_args()
    
    visualize_mesh_with_landmarks(args.mesh, args.landmarks)


if __name__ == '__main__':
    main()