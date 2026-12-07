"""
Prepare 2D wine data for testing the dimension_reduction_2d_to_1d.py script.
Extracts 2 features from the wine quality dataset.
"""
import pandas as pd
import numpy as np
import os

def prepare_wine_2d(
    red_path='./data/wine_quality/winequality-red.csv',
    white_path='./data/wine_quality/winequality-white.csv',
    feature1='alcohol',
    feature2='pH',
    output_path='./data/wine_2d_data.npy',
    combine_wines=True
):
    """
    Extract 2 features from wine dataset and save as 2D numpy array.

    Args:
        red_path: Path to red wine CSV
        white_path: Path to white wine CSV
        feature1: First feature to extract
        feature2: Second feature to extract
        output_path: Where to save the 2D array
        combine_wines: Whether to combine red and white wines
    """
    # Load data
    red = pd.read_csv(red_path, sep=';')
    white = pd.read_csv(white_path, sep=';')

    print(f"Red wine samples: {len(red)}")
    print(f"White wine samples: {len(white)}")
    print(f"\nAvailable features: {list(red.columns)}")

    if combine_wines:
        # Add wine type indicator
        red['wine_type'] = 0  # red
        white['wine_type'] = 1  # white
        data = pd.concat([red, white], ignore_index=True)
        print(f"\nCombined dataset: {len(data)} samples")
    else:
        data = red  # or could be white
        print(f"\nUsing red wine only: {len(data)} samples")

    # Extract 2 features
    if feature1 not in data.columns or feature2 not in data.columns:
        raise ValueError(f"Features {feature1} or {feature2} not found in data")

    X_2d = data[[feature1, feature2]].values
    quality = data['quality'].values

    # Z-score normalization
    X_2d_normalized = (X_2d - X_2d.mean(axis=0)) / X_2d.std(axis=0)

    # Create output directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save 2D data
    np.save(output_path, X_2d_normalized)
    print(f"\n✓ Saved 2D data ({X_2d_normalized.shape}) to: {output_path}")

    # Also save quality scores for later analysis
    quality_path = output_path.replace('.npy', '_quality.npy')
    np.save(quality_path, quality)
    print(f"✓ Saved quality scores to: {quality_path}")

    # Print statistics
    print(f"\nFeature statistics (after normalization):")
    print(f"  {feature1}: mean={X_2d_normalized[:,0].mean():.3f}, std={X_2d_normalized[:,0].std():.3f}")
    print(f"  {feature2}: mean={X_2d_normalized[:,1].mean():.3f}, std={X_2d_normalized[:,1].std():.3f}")
    print(f"\nQuality distribution:")
    for q in sorted(np.unique(quality)):
        count = (quality == q).sum()
        print(f"  Quality {q}: {count} samples ({100*count/len(quality):.1f}%)")

    return X_2d_normalized, quality


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Prepare 2D wine data for dimension reduction')
    parser.add_argument('--red', default='./data/wine_quality/winequality-red.csv',
                        help='Path to red wine CSV')
    parser.add_argument('--white', default='./data/wine_quality/winequality-white.csv',
                        help='Path to white wine CSV')
    parser.add_argument('--feature1', default='alcohol',
                        help='First feature to extract')
    parser.add_argument('--feature2', default='pH',
                        help='Second feature to extract')
    parser.add_argument('--output', default='./data/wine_2d_data.npy',
                        help='Output path for 2D array')
    parser.add_argument('--red-only', action='store_true',
                        help='Use only red wine (default: combine red and white)')

    args = parser.parse_args()

    prepare_wine_2d(
        red_path=args.red,
        white_path=args.white,
        feature1=args.feature1,
        feature2=args.feature2,
        output_path=args.output,
        combine_wines=not args.red_only
    )
