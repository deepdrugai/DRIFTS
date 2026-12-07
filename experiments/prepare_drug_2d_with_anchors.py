"""
Prepare 2D drug data with anchor points for 2D→1D dimension reduction.

This script extracts:
1. Complete 2D data (pairs with both measurements)
2. X-only anchors (pairs with only first measurement)
3. Y-only anchors (pairs with only second measurement)

Usage:
    python experiments/prepare_drug_2d_with_anchors.py --x-type ki --y-type ic50
    python experiments/prepare_drug_2d_with_anchors.py --x-type kd --y-type ic50
"""

import argparse
import numpy as np
import pandas as pd
import os
from collections import defaultdict


def safe_float(val):
    """Convert value to float, handling special characters."""
    try:
        val = str(val).strip().replace("<", "").replace(">", "")
        return float(val)
    except:
        return None


def to_p_nM(x):
    """Convert nM concentration to p-scale."""
    if x is None or x <= 0:
        return None
    return -np.log10(x / 1e9)


def load_measurements(path, name):
    """Load measurement file and return dictionary."""
    print(f"Loading {name} from {path}...")
    df = pd.read_csv(path, sep="\t", on_bad_lines='skip')
    df.columns = ["DrugID", "ProteinID", name]

    measurement_map = {}
    for _, row in df.iterrows():
        key = (row.DrugID, row.ProteinID)
        val = safe_float(row[name])
        p_val = to_p_nM(val)
        if p_val is not None:
            measurement_map[key] = p_val

    print(f"  Loaded {len(measurement_map)} valid {name} measurements")
    return measurement_map


def subsample_anchors(anchors, max_anchors=5000, method='quantile', seed=42):
    """
    Subsample anchors to a manageable number.

    Args:
        anchors: (N, 1) array of anchor points
        max_anchors: Maximum number of anchors to keep
        method: 'quantile' or 'random'
        seed: Random seed

    Returns:
        Subsampled anchor array
    """
    if anchors.shape[0] <= max_anchors:
        return anchors

    print(f"  Subsampling {anchors.shape[0]} anchors to {max_anchors} using {method} method...")

    rng = np.random.default_rng(seed)

    if method == 'random':
        indices = rng.choice(anchors.shape[0], max_anchors, replace=False)
        return anchors[indices]

    elif method == 'quantile':
        # Stratified sampling based on quantiles
        quantiles = np.linspace(0, 100, max_anchors)
        sampled = np.percentile(anchors, quantiles, axis=0)
        return sampled.reshape(-1, 1)

    else:
        raise ValueError(f"Unknown method: {method}")


def prepare_2d_with_anchors(x_map, y_map, x_name, y_name, output_dir, max_anchors=5000):
    """
    Extract complete 2D data and anchor points.

    Args:
        x_map: Dictionary of x measurements
        y_map: Dictionary of y measurements
        x_name: Name of x measurement
        y_name: Name of y measurement
        output_dir: Output directory
        max_anchors: Maximum anchors per axis (default: 5000)

    Returns:
        data_2d: (N, 2) array with both measurements
        anchors_x: (M, 1) array with only x measurement
        anchors_y: (K, 1) array with only y measurement
    """
    # Get all unique keys
    all_keys = set(x_map.keys()) | set(y_map.keys())
    print(f"\nTotal unique drug-protein pairs: {len(all_keys)}")

    complete_2d = []
    anchors_x = []
    anchors_y = []

    for key in all_keys:
        x_val = x_map.get(key, None)
        y_val = y_map.get(key, None)

        if x_val is not None and y_val is not None:
            # Both measurements available
            complete_2d.append([x_val, y_val])
        elif x_val is not None and y_val is None:
            # Only x available → x-anchor
            anchors_x.append([x_val])
        elif y_val is not None and x_val is None:
            # Only y available → y-anchor
            anchors_y.append([y_val])

    # Convert to arrays
    data_2d = np.array(complete_2d, dtype=np.float32)
    anchors_x = np.array(anchors_x, dtype=np.float32) if len(anchors_x) > 0 else np.empty((0, 1), dtype=np.float32)
    anchors_y = np.array(anchors_y, dtype=np.float32) if len(anchors_y) > 0 else np.empty((0, 1), dtype=np.float32)

    print(f"\n=== Data Summary (Before Subsampling) ===")
    print(f"Complete 2D points (both {x_name} and {y_name}): {data_2d.shape[0]}")
    print(f"X-anchors (only {x_name}): {anchors_x.shape[0]}")
    print(f"Y-anchors (only {y_name}): {anchors_y.shape[0]}")

    # Subsample anchors to avoid computational explosion
    if anchors_x.shape[0] > max_anchors:
        anchors_x = subsample_anchors(anchors_x, max_anchors=max_anchors, method='quantile')
    if anchors_y.shape[0] > max_anchors:
        anchors_y = subsample_anchors(anchors_y, max_anchors=max_anchors, method='quantile')

    print(f"\n=== Data Summary (After Subsampling) ===")
    print(f"Complete 2D points: {data_2d.shape[0]}")
    print(f"X-anchors (subsampled): {anchors_x.shape[0]}")
    print(f"Y-anchors (subsampled): {anchors_y.shape[0]}")

    # Z-score normalization for 2D data
    if data_2d.shape[0] > 0:
        mean_2d = data_2d.mean(axis=0)
        std_2d = data_2d.std(axis=0)
        data_2d_norm = (data_2d - mean_2d) / (std_2d + 1e-8)

        # Normalize anchors using same statistics
        if anchors_x.shape[0] > 0:
            anchors_x_norm = (anchors_x - mean_2d[0]) / (std_2d[0] + 1e-8)
        else:
            anchors_x_norm = anchors_x

        if anchors_y.shape[0] > 0:
            anchors_y_norm = (anchors_y - mean_2d[1]) / (std_2d[1] + 1e-8)
        else:
            anchors_y_norm = anchors_y

        print(f"\n=== Normalization Stats ===")
        print(f"{x_name}: mean={mean_2d[0]:.3f}, std={std_2d[0]:.3f}")
        print(f"{y_name}: mean={mean_2d[1]:.3f}, std={std_2d[1]:.3f}")
    else:
        print("ERROR: No complete 2D data points found!")
        return None

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save files
    data_path = os.path.join(output_dir, f"drug_2d_{x_name}_{y_name}.npy")
    anchor_x_path = os.path.join(output_dir, f"anchors_x_{x_name}.csv")
    anchor_y_path = os.path.join(output_dir, f"anchors_y_{y_name}.csv")

    np.save(data_path, data_2d_norm)
    print(f"\n✓ Saved 2D data to: {data_path}")

    if anchors_x_norm.shape[0] > 0:
        pd.DataFrame(anchors_x_norm, columns=[x_name]).to_csv(anchor_x_path, index=False)
        print(f"✓ Saved {anchors_x_norm.shape[0]} x-anchors to: {anchor_x_path}")
    else:
        print(f"⚠ No x-anchors found")

    if anchors_y_norm.shape[0] > 0:
        pd.DataFrame(anchors_y_norm, columns=[y_name]).to_csv(anchor_y_path, index=False)
        print(f"✓ Saved {anchors_y_norm.shape[0]} y-anchors to: {anchor_y_path}")
    else:
        print(f"⚠ No y-anchors found")

    return data_2d_norm, anchors_x_norm, anchors_y_norm


def main():
    parser = argparse.ArgumentParser(description='Prepare 2D drug data with anchor points')
    parser.add_argument('--x-type', required=True, choices=['ki', 'kd', 'ic50', 'ec50'],
                       help='Measurement type for X-axis')
    parser.add_argument('--y-type', required=True, choices=['ki', 'kd', 'ic50', 'ec50'],
                       help='Measurement type for Y-axis')
    parser.add_argument('--ki-path', default='./data/raw/gf-ki.txt',
                       help='Path to Ki measurements')
    parser.add_argument('--kd-path', default='./data/raw/gf-kd.txt',
                       help='Path to Kd measurements')
    parser.add_argument('--ic50-path', default='./data/raw/gf-ic50.txt',
                       help='Path to IC50 measurements')
    parser.add_argument('--ec50-path', default='./data/raw/gf-ec50.txt',
                       help='Path to EC50 measurements')
    parser.add_argument('--output-dir', default='./data',
                       help='Output directory for prepared data')
    parser.add_argument('--max-anchors', type=int, default=5000,
                       help='Maximum number of anchors per axis (default: 5000)')

    args = parser.parse_args()

    if args.x_type == args.y_type:
        print("ERROR: X and Y must be different measurement types!")
        return 1

    # Load data
    paths = {
        'ki': args.ki_path,
        'kd': args.kd_path,
        'ic50': args.ic50_path,
        'ec50': args.ec50_path
    }

    x_map = load_measurements(paths[args.x_type], args.x_type.upper())
    y_map = load_measurements(paths[args.y_type], args.y_type.upper())

    # Prepare 2D data with anchors
    result = prepare_2d_with_anchors(
        x_map, y_map,
        f"p{args.x_type.upper()}",
        f"p{args.y_type.upper()}",
        args.output_dir,
        max_anchors=args.max_anchors
    )

    if result is None:
        return 1

    print("\n✓ Data preparation complete!")
    print("\nNext steps:")
    print(f"  python cascade/dimension_reduction_2d_to_1d.py \\")
    print(f"    --input-2d {args.output_dir}/drug_2d_p{args.x_type.upper()}_p{args.y_type.upper()}.npy \\")
    x_anchor_file = f"{args.output_dir}/anchors_x_p{args.x_type.upper()}.csv"
    y_anchor_file = f"{args.output_dir}/anchors_y_p{args.y_type.upper()}.csv"
    print(f"    --anchor-x-csv {x_anchor_file} \\")
    print(f"    --anchor-y-csv {y_anchor_file} \\")
    print(f"    --output-dir ./results_drug_2d_1d_{args.x_type}_{args.y_type} \\")
    print(f"    --model-save-path ./models/drug_2d_to_1d_{args.x_type}_{args.y_type}.pth \\")
    print(f"    --epochs 1000 \\")
    print(f"    --patience 50")

    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
