"""
Analyze and Visualize Pipeline Results

This script loads the pipeline results and creates visualizations
to interpret the final 1D projections.

Usage:
    python cascade/analyze_results.py --results ./pipeline_results/pipeline_results_TIMESTAMP.npz
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


def load_results(results_path):
    """Load pipeline results."""
    print(f"\n[Loading] {results_path}")
    data = np.load(results_path)

    print(f"\n[Available arrays in file]:")
    for key in sorted(data.files):
        print(f"  {key}: {data[key].shape}")

    return data


def plot_1d_projections(data, output_dir):
    """Plot and analyze 1D projections."""
    os.makedirs(output_dir, exist_ok=True)

    # Extract data
    data_4d = data['data_4d']
    x_1d = data['1d_xy_x'].squeeze()
    y_1d = data['1d_xy_y'].squeeze()

    # Open report file
    report_path = os.path.join(output_dir, 'analysis_report.txt')
    report = open(report_path, 'w')

    def log(msg):
        """Print and write to file."""
        print(msg)
        report.write(msg + '\n')

    log(f"\n{'='*70}")
    log("DIMENSION REDUCTION ANALYSIS REPORT")
    log('='*70)

    # Detect cascade path from data keys
    log(f"\n[Cascade Path]")
    if '3d_xyz' in data.files:
        log("  4D → 3D: xyz projection")
    elif '3d_wxy' in data.files:
        log("  4D → 3D: wxy projection")
    elif '3d_wxz' in data.files:
        log("  4D → 3D: wxz projection")
    elif '3d_wyz' in data.files:
        log("  4D → 3D: wyz projection")

    if '2d_xy' in data.files:
        log("  3D → 2D: xy plane")
    if '2d_yz' in data.files and '1d_yz_x' in data.files:
        log("  3D → 2D: yz plane")
    if '2d_zx' in data.files and '1d_zx_x' in data.files:
        log("  3D → 2D: zx plane")

    if '1d_xy_x' in data.files:
        log("  2D → 1D: xy plane processed")
    if '1d_yz_x' in data.files:
        log("  2D → 1D: yz plane processed")
    if '1d_zx_x' in data.files:
        log("  2D → 1D: zx plane processed")

    log(f"\n[1D Projections]")
    log(f"  X-axis: shape={x_1d.shape}, range=[{x_1d.min():.4f}, {x_1d.max():.4f}]")
    log(f"  Y-axis: shape={y_1d.shape}, range=[{y_1d.min():.4f}, {y_1d.max():.4f}]")

    # 1. Distribution histograms
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(x_1d, bins=30, alpha=0.7, color='blue', edgecolor='black')
    axes[0].set_xlabel('X-axis value')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of X-axis Projection')
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(y_1d, bins=30, alpha=0.7, color='green', edgecolor='black')
    axes[1].set_xlabel('Y-axis value')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Y-axis Projection')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '1_distributions.png'), dpi=150)
    log(f"\n[Plots Generated]")
    log(f"  Saved: {output_dir}/1_distributions.png")
    plt.close()

    # 2. X vs Y scatter plot
    fig, ax = plt.subplots(figsize=(8, 8))
    scatter = ax.scatter(x_1d, y_1d, alpha=0.6, s=50, c=range(len(x_1d)), cmap='viridis')
    ax.set_xlabel('X-axis (1D projection)')
    ax.set_ylabel('Y-axis (1D projection)')
    ax.set_title('1D Projections: X vs Y\n(Each point is a drug-protein pair)')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='Sample index')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '2_x_vs_y.png'), dpi=150)
    log(f"  Saved: {output_dir}/2_x_vs_y.png")
    plt.close()

    # 3. Compare with original 4D dimensions
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    labels_4d = ['pKi', 'pKd', 'pIC50', 'pEC50']

    for i in range(4):
        ax = axes[i // 2, i % 2]
        ax.scatter(x_1d, data_4d[:, i], alpha=0.5, s=30, label=labels_4d[i])
        ax.set_xlabel('X-axis (1D projection)')
        ax.set_ylabel(labels_4d[i])
        ax.set_title(f'X-axis vs {labels_4d[i]}')
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '3_x_vs_original_4d.png'), dpi=150)
    log(f"  Saved: {output_dir}/3_x_vs_original_4d.png")
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for i in range(4):
        ax = axes[i // 2, i % 2]
        ax.scatter(y_1d, data_4d[:, i], alpha=0.5, s=30, label=labels_4d[i])
        ax.set_xlabel('Y-axis (1D projection)')
        ax.set_ylabel(labels_4d[i])
        ax.set_title(f'Y-axis vs {labels_4d[i]}')
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '4_y_vs_original_4d.png'), dpi=150)
    log(f"  Saved: {output_dir}/4_y_vs_original_4d.png")
    plt.close()

    # 4. Statistics
    log(f"\n[Statistics]")
    log(f"  X-axis:")
    log(f"    Mean: {x_1d.mean():.4f}")
    log(f"    Std:  {x_1d.std():.4f}")
    log(f"    Median: {np.median(x_1d):.4f}")
    log(f"  Y-axis:")
    log(f"    Mean: {y_1d.mean():.4f}")
    log(f"    Std:  {y_1d.std():.4f}")
    log(f"    Median: {np.median(y_1d):.4f}")

    # 5. Correlation with original dimensions
    log(f"\n[Correlation with original 4D dimensions]")
    log(f"  X-axis correlations:")
    for i, label in enumerate(labels_4d):
        corr = np.corrcoef(x_1d, data_4d[:, i])[0, 1]
        log(f"    {label}: {corr:.4f}")

    log(f"  Y-axis correlations:")
    for i, label in enumerate(labels_4d):
        corr = np.corrcoef(y_1d, data_4d[:, i])[0, 1]
        log(f"    {label}: {corr:.4f}")

    log(f"\n{'='*70}")
    log(f"Report saved to: {report_path}")
    log('='*70)

    report.close()
    return report_path


def plot_cascade_comparison(data, output_dir):
    """Show the dimension reduction cascade visually."""

    # Get one sample point to trace through cascade
    sample_idx = 0

    data_4d = data['data_4d'][sample_idx]
    xyz_3d = data['3d_xyz'][sample_idx]
    xy_2d = data['2d_xy'][sample_idx]
    x_1d = data['1d_xy_x'][sample_idx]
    y_1d = data['1d_xy_y'][sample_idx]

    print(f"\n[Cascade Example - Sample {sample_idx}]")
    print(f"  4D: {data_4d}")
    print(f"  3D (xyz): {xyz_3d}")
    print(f"  2D (xy): {xy_2d}")
    print(f"  1D (x): {x_1d}")
    print(f"  1D (y): {y_1d}")

    # Create cascade visualization
    fig, ax = plt.subplots(figsize=(12, 6))

    stages = ['4D\n(pKi, pKd,\npIC50, pEC50)', '3D\n(xyz)', '2D\n(xy)', '1D\n(x, y)']
    values = [
        f"{data_4d[0]:.2f}, {data_4d[1]:.2f},\n{data_4d[2]:.2f}, {data_4d[3]:.2f}",
        f"{xyz_3d[0]:.2f}, {xyz_3d[1]:.2f},\n{xyz_3d[2]:.2f}",
        f"{xy_2d[0]:.2f}, {xy_2d[1]:.2f}",
        f"{x_1d[0]:.2f}, {y_1d[0]:.2f}"
    ]

    y_pos = 0.5
    for i, (stage, value) in enumerate(zip(stages, values)):
        x_pos = i * 3

        # Stage box
        ax.text(x_pos, y_pos + 0.5, stage, ha='center', va='center',
               bbox=dict(boxstyle='round', facecolor='lightblue', edgecolor='black', linewidth=2),
               fontsize=12, fontweight='bold')

        # Values
        ax.text(x_pos, y_pos - 0.5, value, ha='center', va='center',
               bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='gray'),
               fontsize=10, family='monospace')

        # Arrow
        if i < len(stages) - 1:
            ax.annotate('', xy=(x_pos + 1.2, y_pos + 0.5), xytext=(x_pos + 1.8, y_pos + 0.5),
                       arrowprops=dict(arrowstyle='->', lw=3, color='darkgreen'))

    ax.set_xlim(-1, 10)
    ax.set_ylim(-1, 2)
    ax.axis('off')
    ax.set_title(f'Dimension Reduction Cascade - Sample Point {sample_idx}', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '5_cascade_example.png'), dpi=150, bbox_inches='tight')
    plt.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze pipeline results")
    parser.add_argument("--results", required=True,
                       help="Path to pipeline_results_TIMESTAMP.npz file")
    parser.add_argument("--output-dir", default="./analysis",
                       help="Directory to save analysis plots")

    args = parser.parse_args(argv)

    # Load results
    data = load_results(args.results)

    # Create visualizations
    print(f"\n{'='*70}")
    print("CREATING VISUALIZATIONS")
    print('='*70)

    report_path = plot_1d_projections(data, args.output_dir)
    plot_cascade_comparison(data, args.output_dir)

    print(f"\n{'='*70}")
    print("ANALYSIS COMPLETE")
    print('='*70)
    print(f"\nAll files saved to: {args.output_dir}/")
    print("\n[Generated plots]")
    print("  1_distributions.png     - Histograms of x and y projections")
    print("  2_x_vs_y.png           - Scatter plot of final 1D projections")
    print("  3_x_vs_original_4d.png - How x-axis relates to original dimensions")
    print("  4_y_vs_original_4d.png - How y-axis relates to original dimensions")
    print("  5_cascade_example.png  - Example of one point through the cascade")
    print(f"\n[Text report]")
    print(f"  analysis_report.txt    - Complete analysis with interpretation guide")
    print(f"\nOpen the text report to understand what the results mean.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
