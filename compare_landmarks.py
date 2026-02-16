
import os
import math
import itertools
import argparse
import sys

# Fixed Order for the 23-point Custom Model (ALPHABETICAL - as used in training)
# This order is determined by prepare_custom.py which sorts landmarks alphabetically
LANDMARK_ORDER = [
    "Al_L",
    "Al_R",
    "Ch_L",
    "Ch_R",
    "Col",
    "End_L",
    "End_R",
    "Ex_L",
    "Ex_R",
    "G",
    "Gn",
    "Go_L",
    "Go_R",
    "Li",
    "Ls",
    "Me",
    "N",
    "Pg",
    "Phi",
    "Prn",
    "Sn",
    "Stm",
    "Tr"
]

def read_predictions(file_path):
    points = []
    try:
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    points.append((x, y, z))
    except Exception as e:
        print(f"Error reading prediction file: {e}")
        sys.exit(1)
    return points

def parse_ground_truth(file_path):
    gt = []
    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                parts = line.split(',')
                # Flexible parsing: Name,X,Y,Z or X,Y,Z (skipping naive unnamed)
                # Assuming format: Name,X,Y,Z based on user interaction
                if len(parts) >= 4:
                    name = parts[0]
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    gt.append({'name': name, 'x': x, 'y': y, 'z': z})
                else:
                    # Try space separation if comma fails
                    parts = line.split()
                    if len(parts) >= 4:
                        name = parts[0]
                        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                        gt.append({'name': name, 'x': x, 'y': y, 'z': z})
    except Exception as e:
        print(f"Error reading ground truth file: {e}")
        sys.exit(1)
    return gt

def dist(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)

def main():
    parser = argparse.ArgumentParser(description='Compare Landmark Predictions with Ground Truth')
    parser.add_argument('--gt', required=True, help='Path to Ground Truth file (Name,X,Y,Z)')
    parser.add_argument('--pred', required=True, help='Path to Prediction file (X Y Z)')
    parser.add_argument('--output', help='Path to save the report text file', default=None)
    
    args = parser.parse_args()
    
    if not os.path.exists(args.gt):
        print(f"Error: GT file {args.gt} not found.")
        return
    if not os.path.exists(args.pred):
        print(f"Error: Pred file {args.pred} not found.")
        return

    predicted_points_raw = read_predictions(args.pred)
    ground_truth_list = parse_ground_truth(args.gt)

    # Output handler
    f_out = None
    if args.output:
        try:
            f_out = open(args.output, 'w')
        except Exception as e:
            print(f"Error opening output file: {e}")
            return

    def log(msg):
        print(msg)
        if f_out:
            f_out.write(msg + '\n')

    # Validate counts
    if len(predicted_points_raw) != len(LANDMARK_ORDER):
        log(f"Warning: Model output count ({len(predicted_points_raw)}) != Expected Model Order count ({len(LANDMARK_ORDER)}).")
        # Ensure we don't crash if lengths differ
    
    # Label predictions
    labeled_preds = []
    for i, p in enumerate(predicted_points_raw):
        if i < len(LANDMARK_ORDER):
            labeled_preds.append({'name': LANDMARK_ORDER[i], 'p': p, 'idx': i})

    unique_names = sorted(list(set(LANDMARK_ORDER)))
    
    # Header
    log(f"{'Index':<6} {'Name':<6} {'GT (X, Y, Z)':<35} {'Pred (X, Y, Z)':<35} {'Diff (dX, dY, dZ)':<35} {'Error':<10}")
    log("-" * 130)

    total_error_sq = 0
    total_error = 0
    count = 0

    for name in unique_names:
        gts = [g for g in ground_truth_list if g['name'] == name]
        preds = [p for p in labeled_preds if p['name'] == name]
        
        if len(gts) == 0:
            continue
            
        # If we have GTs but no Preds, or mismatch numbers, we take the min count
        n = min(len(gts), len(preds))
        
        if n == 0:
            continue

        # Find best permutation mapping to minimize total error for this group of landmarks
        best_perm_error = float('inf')
        best_perm = None
        
        perm_indices = list(itertools.permutations(range(len(preds)), len(preds)))
        
        # Optimization: If len(preds) != len(gts), we might need combinations.
        # But usually they match (e.g. 2 Al vs 2 Al).
        # If GT has 1 Al and Pred has 2 Al (or vice versa), we compare min(n).
        # Simplify: iterate over permutations of the smaller set size against the other?
        # Actually, simpler logic:
        # Match min(len(gts), len(preds)) points.
        
        # If sizes differ, we need to pick WHICH subset matches. That is complex.
        # For this use case (Face Trademarks), counts usually match (2 Al, 2 Ex, etc).
        # We assume counts match for duplicate landmarks or we use the 'n' calculated.
        
        # We will permute the 'preds' list and take the first 'n' to match 'gts' first 'n'.
        # Note: If preds has 2 items and n=1, we should check which of the 2 is better.
        
        # General approach:
        # 1. Generate all pairings of (GT_i, Pred_j)
        # 2. Find assignment that minimizes sum of costs
        # Since max replicates is small (2 or 3), brute force permutation of the larger list is fine.
        
        if len(preds) >= len(gts):
            # Permute preds, match to fixed gts
            iter_list = list(itertools.permutations(range(len(preds)), len(gts)))
            for indices in iter_list:
                # indices is tuple like (0, 1) meaning gt[0]-pred[0], gt[1]-pred[1]
                current_error = 0
                for i, pred_idx in enumerate(indices):
                    current_error += dist((gts[i]['x'], gts[i]['y'], gts[i]['z']), preds[pred_idx]['p'])
                
                if current_error < best_perm_error:
                    best_perm_error = current_error
                    best_perm = indices # Tuple of pred indices corresponding to gt[0], gt[1]...
                    
            # Print best PERM
            for i, pred_idx in enumerate(best_perm):
                gt = gts[i]
                pred = preds[pred_idx]
                p = pred['p']
                d = dist((gt['x'], gt['y'], gt['z']), p)
                
                dx = p[0] - gt['x']
                dy = p[1] - gt['y']
                dz = p[2] - gt['z']
                
                total_error += d
                total_error_sq += d*d
                count += 1
                
                gt_str = f"({gt['x']:.2f}, {gt['y']:.2f}, {gt['z']:.2f})"
                pred_str = f"({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
                diff_str = f"({dx:.2f}, {dy:.2f}, {dz:.2f})"
                log(f"{pred['idx']:<6} {name:<6} {gt_str:<35} {pred_str:<35} {diff_str:<35} {d:<10.4f}")
                
        else:
            # Permute gts, match to fixed preds
            # This is symmetric but let's just stick to one valid logic for now.
            # If preds < gts, we match all preds to some gts.
            iter_list = list(itertools.permutations(range(len(gts)), len(preds)))
            for indices in iter_list:
                current_error = 0
                for i, gt_idx in enumerate(indices):
                    current_error += dist((gts[gt_idx]['x'], gts[gt_idx]['y'], gts[gt_idx]['z']), preds[i]['p'])
                    
                if current_error < best_perm_error:
                    best_perm_error = current_error
                    best_perm = indices # Tuple of gt indices corresponding to pred[0], pred[1]...
            
            for i, gt_idx in enumerate(best_perm):
                gt = gts[gt_idx]
                pred = preds[i]
                p = pred['p']
                d = dist((gt['x'], gt['y'], gt['z']), p)
                
                dx = p[0] - gt['x']
                dy = p[1] - gt['y']
                dz = p[2] - gt['z']
                
                total_error += d
                total_error_sq += d*d
                count += 1
                
                gt_str = f"({gt['x']:.2f}, {gt['y']:.2f}, {gt['z']:.2f})"
                pred_str = f"({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
                diff_str = f"({dx:.2f}, {dy:.2f}, {dz:.2f})"
                log(f"{pred['idx']:<6} {name:<6} {gt_str:<35} {pred_str:<35} {diff_str:<35} {d:<10.4f}")
    
    if count > 0:
        mse = total_error_sq / count
        mae = total_error / count
        rmse = math.sqrt(mse)
        
        log("-" * 130)
        log(f"Total Points Matched: {count}")
        log(f"Mean Squared Error (MSE): {mse:.4f}")
        log(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
        log(f"Mean Absolute Error (Mean Euclidean Dist): {mae:.4f}")
    else:
        log("No matching landmarks found.")

    if f_out:
        f_out.close()
        print(f"Report saved to {args.output}")

if __name__ == "__main__":
    main()