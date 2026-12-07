# Dimension Reduction Pipeline Usage Guide

This project implements a cascading dimension reduction pipeline for drug-protein affinity data.

## Architecture

```
4D (pKi, pKd, pIC50, pEC50)
    ↓ [4D→3D model]
3D projections (wxy, wxz, wyz, xyz)
    ↓ [3D→2D model]
2D projections (xy, yz, zx)
    ↓ [2D→1D model]
1D projections (x-axis, y-axis)
```

---

## Scripts Overview

### 1. **Standalone Scripts** (Run individual stages)

Each script is **truly standalone** - it only handles its own training stage and can be run independently.

#### `dimension_reduction_4d_fixed_v2.py`
Projects 4D data → 4 different 3D spaces
```bash
python cascade/dimension_reduction_4d_fixed_v2.py \
  --ki ./data/raw/gf-ki.txt \
  --kd ./data/raw/gf-kd.txt \
  --ic50 ./data/raw/gf-ic50.txt \
  --ec50 ./data/raw/gf-ec50.txt \
  --plots-dir ./plots_4d_3d
```
**Output:** Saves trained model to `./models/model_4d_to_3d.pth`

#### `dimension_reduction_3d_to_2d.py`
Projects 3D data → 3 different 2D planes
```bash
python cascade/dimension_reduction_3d_to_2d.py \
  --plots-dir ./plots_3d_2d
```
**Input:** Loads 3D data from Ki, Kd, IC50 files
**Output:** Saves trained model to `./models/model_3d_to_2d.pth`

#### `dimension_reduction_2d_to_1d.py`
Projects 2D data → 2 different 1D axes (truly standalone)
```bash
python cascade/dimension_reduction_2d_to_1d.py \
  --input-2d ./my_2d_data.npy \
  --output-dir ./results_2d_1d \
  --model-save-path ./models/2d_to_1d_standalone.pth
```
**Input:** Any 2D numpy array (.npy) or CSV (.csv)
**Output:**
- Trained model saved to specified path
- 1D projections saved to `output-dir/projections_1d.npz`
- Training plots saved to output directory

---

### 2. **Full Pipeline Script** (Run entire cascade)

#### `full_pipeline.py`
Orchestrates complete 4D→3D→2D→1D pipeline by loading trained models from each stage.

**IMPORTANT:** You must train the individual stages first before running the full pipeline!

```bash
# Step 1: Train individual stages (required first time)
python cascade/dimension_reduction_4d_fixed_v2.py --plots-dir ./plots_4d_3d
python cascade/dimension_reduction_3d_to_2d.py --plots-dir ./plots_3d_2d

# Step 2: Run full pipeline (uses trained models)
python cascade/full_pipeline.py
```

**Options:**
```bash
# Custom data paths
python cascade/full_pipeline.py \
  --ki ./data/raw/gf-ki.txt \
  --kd ./data/raw/gf-kd.txt \
  --ic50 ./data/raw/gf-ic50.txt \
  --ec50 ./data/raw/gf-ec50.txt

# Custom output directory
python cascade/full_pipeline.py --output-dir ./my_results

# Force retrain all models
python cascade/full_pipeline.py --retrain-all

# Retrain specific stages only
python cascade/full_pipeline.py --retrain-4d-3d
python cascade/full_pipeline.py --retrain-3d-2d
python cascade/full_pipeline.py --retrain-2d-1d
```

**How it works:**
1. Loads 4D→3D trained model (or exits if not found)
2. Generates 3D projections
3. Loads 3D→2D trained model (or exits if not found)
4. Generates 2D projections for each 3D space
5. Trains/loads 2D→1D models for each 2D plane
6. Saves all projections to an `.npz` file

---

## Quick Start

### Option A: Run Full Pipeline (Recommended for first-time setup)

```bash
# Step 1: Train each stage independently
python cascade/dimension_reduction_4d_fixed_v2.py \
  --ki ./data/raw/gf-ki.txt \
  --kd ./data/raw/gf-kd.txt \
  --ic50 ./data/raw/gf-ic50.txt \
  --ec50 ./data/raw/gf-ec50.txt \
  --plots-dir ./plots_4d_3d

python cascade/dimension_reduction_3d_to_2d.py --plots-dir ./plots_3d_2d

# Step 2: Run complete pipeline (uses trained models from step 1)
python cascade/full_pipeline.py

# Output:
# - All models saved to ./models/:
#   - model_4d_to_3d.pth (4D→3D)
#   - model_3d_to_2d.pth (3D→2D)
#   - 2d_to_1d_xy.pth (2D→1D for XY plane)
#   - 2d_to_1d_yz.pth (2D→1D for YZ plane)
#   - 2d_to_1d_zx.pth (2D→1D for ZX plane)
# - Final projections saved to ./pipeline_results/pipeline_results_TIMESTAMP.npz
```

### Option B: Run Individual Stages Only

**1. Just 4D→3D:**
```bash
python cascade/dimension_reduction_4d_fixed_v2.py \
  --ki ./data/raw/gf-ki.txt \
  --kd ./data/raw/gf-kd.txt \
  --ic50 ./data/raw/gf-ic50.txt \
  --ec50 ./data/raw/gf-ec50.txt
# Outputs: Model and plots in ./plots/
```

**2. Just 3D→2D:**
```bash
python cascade/dimension_reduction_3d_to_2d.py --plots-dir ./plots_3d_2d
# Outputs: Model in ./models/, plots in ./plots_3d_2d/
```

**3. Just 2D→1D (standalone):**
```bash
# First, you need 2D data (from a .npy or .csv file)
# For example, extract from 3D→2D output:
python -c "import numpy as np; data = np.load('some_2d_data.npy'); print(data.shape)"

# Then run 2D→1D:
python cascade/dimension_reduction_2d_to_1d.py \
  --input-2d ./my_2d_data.npy \
  --output-dir ./results_2d_1d
# Outputs: Model and projections in ./results_2d_1d/
```

---

## Architecture: Standalone + Orchestration

This project follows a **clean separation** architecture:

### Standalone Scripts
Each script (`dimension_reduction_*.py`) is:
- **Completely standalone** - can be run independently
- **Single responsibility** - only handles its own training stage
- **Reusable** - exports functions that can be imported by other scripts

### Full Pipeline Orchestration
The `full_pipeline.py` script:
- **Does NOT duplicate training logic** - imports from standalone scripts
- **Coordinates stages** - loads models and passes data between stages
- **Validates models exist** - exits with helpful error if models not trained
- **Saves combined results** - outputs all projections in a single file

### Model Caching

All models are automatically saved to `./models/` and reused:
- `./models/model_4d_to_3d.pth` - 4D→3D model
- `./models/model_3d_to_2d.pth` - 3D→2D model
- `./models/2d_to_1d_xy.pth` - 2D→1D model (XY plane)
- `./models/2d_to_1d_yz.pth` - 2D→1D model (YZ plane)
- `./models/2d_to_1d_zx.pth` - 2D→1D model (ZX plane)

**Benefits of centralized model directory:**
- Easy to backup all trained models
- Simple to share models with collaborators
- Clear separation between models and visualization outputs

Use `--retrain-*` flags to force retraining.

---

## Data Requirements

### For Full Pipeline (4D→3D→2D→1D):
- `gf-ki.txt` - Ki measurements
- `gf-kd.txt` - Kd measurements
- `gf-ic50.txt` - IC50 measurements
- `gf-ec50.txt` - EC50 measurements

### For 3D→2D→1D Pipeline:
- `gf-ki.txt`
- `gf-kd.txt`
- `gf-ic50.txt`

---

## Output

### Visualizations
Each script generates plots in its respective directory:
- Training loss curves
- Original vs projected data scatter plots
- Distribution histograms
- Distance correlation plots (PCC scores)

### Saved Models
Models are cached in `./models/` for reuse

### Results Files
`full_pipeline.py` saves `.npz` files with all projections

---

## Examples

### Example 1: Quick Test
```bash
# Run 2D→1D with defaults (fastest)
python cascade/dimension_reduction_2d_to_1d.py
```

### Example 2: Full Pipeline with Custom Settings
```bash
python cascade/full_pipeline.py \
  --output-dir ./results_experiment1 \
  --models-dir ./models_experiment1 \
  --retrain-all
```

### Example 3: Force Retrain 3D→2D Model
```bash
python cascade/dimension_reduction_2d_to_1d.py --retrain-3d-2d
```

---

## Performance Metrics

The scripts report **Pearson Correlation Coefficients (PCC)** between:
- Original space pairwise distances
- Projected space pairwise distances

**PCC interpretation:**
- 0.9-1.0: Excellent preservation
- 0.7-0.9: Good preservation
- 0.5-0.7: Moderate preservation
- <0.5: Poor preservation

---

## Troubleshooting

**Q: `full_pipeline.py` says "No trained 4D→3D model found"**
```bash
# You need to train the 4D→3D model first
python cascade/dimension_reduction_4d_fixed_v2.py \
  --ki ./data/raw/gf-ki.txt \
  --kd ./data/raw/gf-kd.txt \
  --ic50 ./data/raw/gf-ic50.txt \
  --ec50 ./data/raw/gf-ec50.txt \
  --plots-dir ./plots_4d_3d
```

**Q: `full_pipeline.py` says "No trained 3D→2D model found"**
```bash
# You need to train the 3D→2D model first
python cascade/dimension_reduction_3d_to_2d.py --plots-dir ./plots_3d_2d
```

**Q: Script can't find data files**
```bash
# Ensure you're in the correct directory
cd /path/to/Dimension_reduction
ls gf-*.txt  # Should show 4 files: gf-ki.txt, gf-kd.txt, gf-ic50.txt, gf-ec50.txt
```

**Q: Want to start fresh and retrain everything**
```bash
# Delete all cached models
rm -rf ./models/
rm -rf ./plots_*/

# Retrain from scratch
python cascade/dimension_reduction_4d_fixed_v2.py --plots-dir ./plots_4d_3d
python cascade/dimension_reduction_3d_to_2d.py --plots-dir ./plots_3d_2d
python cascade/full_pipeline.py  # Will train 2D→1D models automatically
```

**Q: How do I use the standalone 2D→1D script?**
```bash
# You need 2D input data (not 3D or 4D)
# Option 1: From numpy array
python cascade/dimension_reduction_2d_to_1d.py --input-2d ./my_2d_data.npy

# Option 2: From CSV
python cascade/dimension_reduction_2d_to_1d.py --input-2d ./my_2d_data.csv

# Note: The script expects shape (N, 2) where N is number of samples
```

**Q: Out of memory**
```bash
# Reduce batch size in the scripts (edit the .py files)
# Or use fewer data points for testing
```

---

## Requirements

```bash
pip install torch numpy pandas matplotlib scikit-learn tqdm
```
