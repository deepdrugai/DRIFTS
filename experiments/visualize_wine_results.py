"""
Visualize wine 2D→1D dimension reduction results.
Shows how quality scores are distributed in the reduced spaces.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

def visualize_wine_projections(
    data_2d_path='./data/wine_2d_data.npy',
    quality_path='./data/wine_2d_data_quality.npy',
    projections_path='./results_wine_2d_1d/projections_1d.npz',
    output_dir='./results_wine_2d_1d/'
):
    """Visualize 2D data and 1D projections colored by wine quality."""

    # Load data
    data_2d = np.load(data_2d_path)
    quality = np.load(quality_path)
    projections = np.load(projections_path)

    proj_x = projections['proj_x'].flatten()
    proj_y = projections['proj_y'].flatten()

    print(f"Loaded {len(data_2d)} samples")
    print(f"2D data shape: {data_2d.shape}")
    print(f"1D projection X shape: {proj_x.shape}")
    print(f"1D projection Y shape: {proj_y.shape}")
    print(f"Quality range: {quality.min()} to {quality.max()}")

    # Create figure with multiple subplots
    fig = plt.figure(figsize=(16, 10))

    # 1. Original 2D data colored by quality
    ax1 = plt.subplot(2, 3, 1)
    scatter1 = ax1.scatter(data_2d[:, 0], data_2d[:, 1], c=quality,
                          cmap='RdYlGn', s=10, alpha=0.6, vmin=3, vmax=9)
    ax1.set_xlabel('Alcohol (normalized)')
    ax1.set_ylabel('pH (normalized)')
    ax1.set_title('Original 2D: Alcohol vs pH\n(colored by quality)')
    plt.colorbar(scatter1, ax=ax1, label='Wine Quality')
    ax1.grid(True, alpha=0.3)

    # 2. 1D projection X colored by quality
    ax2 = plt.subplot(2, 3, 2)
    scatter2 = ax2.scatter(proj_x, np.zeros_like(proj_x), c=quality,
                          cmap='RdYlGn', s=10, alpha=0.6, vmin=3, vmax=9)
    ax2.set_xlabel('Projection X (1D)')
    ax2.set_yticks([])
    ax2.set_title('1D Projection: X-axis\n(colored by quality)')
    ax2.set_ylim(-0.1, 0.1)
    plt.colorbar(scatter2, ax=ax2, label='Wine Quality')
    ax2.grid(True, alpha=0.3, axis='x')

    # 3. 1D projection Y colored by quality
    ax3 = plt.subplot(2, 3, 3)
    scatter3 = ax3.scatter(proj_y, np.zeros_like(proj_y), c=quality,
                          cmap='RdYlGn', s=10, alpha=0.6, vmin=3, vmax=9)
    ax3.set_xlabel('Projection Y (1D)')
    ax3.set_yticks([])
    ax3.set_title('1D Projection: Y-axis\n(colored by quality)')
    ax3.set_ylim(-0.1, 0.1)
    plt.colorbar(scatter3, ax=ax3, label='Wine Quality')
    ax3.grid(True, alpha=0.3, axis='x')

    # 4. Histograms of projections by quality
    ax4 = plt.subplot(2, 3, 4)
    quality_levels = sorted(np.unique(quality))
    for q in quality_levels:
        mask = (quality == q)
        ax4.hist(proj_x[mask], bins=30, alpha=0.5, label=f'Quality {q}')
    ax4.set_xlabel('Projection X')
    ax4.set_ylabel('Count')
    ax4.set_title('Distribution of X-projection by Quality')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. Histograms of projections by quality (Y-axis)
    ax5 = plt.subplot(2, 3, 5)
    for q in quality_levels:
        mask = (quality == q)
        ax5.hist(proj_y[mask], bins=30, alpha=0.5, label=f'Quality {q}')
    ax5.set_xlabel('Projection Y')
    ax5.set_ylabel('Count')
    ax5.set_title('Distribution of Y-projection by Quality')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6. Quality statistics per projection bin
    ax6 = plt.subplot(2, 3, 6)

    # Bin proj_x and calculate mean quality per bin
    n_bins = 20
    bins = np.linspace(proj_x.min(), proj_x.max(), n_bins+1)
    bin_indices = np.digitize(proj_x, bins)

    mean_quality_per_bin = []
    bin_centers = []
    for i in range(1, n_bins+1):
        mask = (bin_indices == i)
        if mask.sum() > 0:
            mean_quality_per_bin.append(quality[mask].mean())
            bin_centers.append((bins[i-1] + bins[i]) / 2)

    ax6.plot(bin_centers, mean_quality_per_bin, 'o-', linewidth=2, markersize=8)
    ax6.set_xlabel('Projection X (binned)')
    ax6.set_ylabel('Mean Wine Quality')
    ax6.set_title('Mean Quality vs X-projection')
    ax6.grid(True, alpha=0.3)
    ax6.axhline(y=quality.mean(), color='r', linestyle='--',
                label=f'Overall mean: {quality.mean():.2f}')
    ax6.legend()

    plt.tight_layout()
    output_path = f'{output_dir}/wine_analysis.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved visualization to: {output_path}")
    plt.close()

    # Print statistics
    print("\n=== Quality Statistics ===")
    print(f"Overall mean quality: {quality.mean():.2f} ± {quality.std():.2f}")

    print("\n=== Correlation Analysis ===")
    from scipy.stats import pearsonr

    corr_x_quality, p_x = pearsonr(proj_x, quality)
    corr_y_quality, p_y = pearsonr(proj_y, quality)
    corr_alcohol_quality, p_alc = pearsonr(data_2d[:, 0], quality)
    corr_ph_quality, p_ph = pearsonr(data_2d[:, 1], quality)

    print(f"Alcohol (2D) ↔ Quality: r={corr_alcohol_quality:.3f} (p={p_alc:.3e})")
    print(f"pH (2D) ↔ Quality:      r={corr_ph_quality:.3f} (p={p_ph:.3e})")
    print(f"Projection X ↔ Quality: r={corr_x_quality:.3f} (p={p_x:.3e})")
    print(f"Projection Y ↔ Quality: r={corr_y_quality:.3f} (p={p_y:.3e})")


if __name__ == '__main__':
    visualize_wine_projections()
