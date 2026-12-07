"""Count unique drug-protein pairs across all dimension files."""
import pandas as pd
from collections import defaultdict

def safe_float(val):
    try:
        val = str(val).strip().replace("<", "").replace(">", "")
        return float(val)
    except:
        return None

# Read all files
print("Loading data files...")
ki = pd.read_csv("./data/raw/gf-ki.txt", sep="\t", on_bad_lines='skip')
kd = pd.read_csv("./data/raw/gf-kd.txt", sep="\t", on_bad_lines='skip')
ic50 = pd.read_csv("./data/raw/gf-ic50.txt", sep="\t", on_bad_lines='skip')
ec50 = pd.read_csv("./data/raw/gf-ec50.txt", sep="\t", on_bad_lines='skip')

ki.columns = ["DrugID", "ProteinID", "Ki"]
kd.columns = ["DrugID", "ProteinID", "Kd"]
ic50.columns = ["DrugID", "ProteinID", "IC50"]
ec50.columns = ["DrugID", "ProteinID", "EC50"]

# Create maps with valid values only
ki_map = {(r.DrugID, r.ProteinID): safe_float(r.Ki) for _, r in ki.iterrows() if safe_float(r.Ki) is not None}
kd_map = {(r.DrugID, r.ProteinID): safe_float(r.Kd) for _, r in kd.iterrows() if safe_float(r.Kd) is not None}
ic50_map = {(r.DrugID, r.ProteinID): safe_float(r.IC50) for _, r in ic50.iterrows() if safe_float(r.IC50) is not None}
ec50_map = {(r.DrugID, r.ProteinID): safe_float(r.EC50) for _, r in ec50.iterrows() if safe_float(r.EC50) is not None}

print(f"\n{'='*70}")
print("UNIQUE PAIRS PER FILE (with valid values)")
print('='*70)
print(f"Ki:    {len(ki_map):,} unique pairs")
print(f"Kd:    {len(kd_map):,} unique pairs")
print(f"IC50:  {len(ic50_map):,} unique pairs")
print(f"EC50:  {len(ec50_map):,} unique pairs")

# Get all unique pairs across all files
all_pairs = set(ki_map.keys()) | set(kd_map.keys()) | set(ic50_map.keys()) | set(ec50_map.keys())
print(f"\nTotal unique pairs across all files: {len(all_pairs):,}")

# Count how many dimensions each pair appears in
dimension_counts = defaultdict(int)
for pair in all_pairs:
    count = 0
    if pair in ki_map: count += 1
    if pair in kd_map: count += 1
    if pair in ic50_map: count += 1
    if pair in ec50_map: count += 1
    dimension_counts[count] += 1

print(f"\n{'='*70}")
print("PAIRS BY NUMBER OF DIMENSIONS")
print('='*70)
for num_dims in sorted(dimension_counts.keys()):
    print(f"Pairs with exactly {num_dims} dimension(s): {dimension_counts[num_dims]:,}")

# Get pairs with all 4 dimensions
pairs_4d = set(ki_map.keys()) & set(kd_map.keys()) & set(ic50_map.keys()) & set(ec50_map.keys())
print(f"\n{'='*70}")
print("COMPLETE 4D MEASUREMENTS")
print('='*70)
print(f"Pairs with all 4 dimensions: {len(pairs_4d):,}")

# Additional useful combinations
pairs_3d_Ki_Kd_IC50 = set(ki_map.keys()) & set(kd_map.keys()) & set(ic50_map.keys())
pairs_3d_Ki_Kd_EC50 = set(ki_map.keys()) & set(kd_map.keys()) & set(ec50_map.keys())
pairs_3d_Ki_IC50_EC50 = set(ki_map.keys()) & set(ic50_map.keys()) & set(ec50_map.keys())
pairs_3d_Kd_IC50_EC50 = set(kd_map.keys()) & set(ic50_map.keys()) & set(ec50_map.keys())

print(f"\n{'='*70}")
print("SPECIFIC 3D COMBINATIONS")
print('='*70)
print(f"Ki + Kd + IC50:  {len(pairs_3d_Ki_Kd_IC50):,}")
print(f"Ki + Kd + EC50:  {len(pairs_3d_Ki_Kd_EC50):,}")
print(f"Ki + IC50 + EC50: {len(pairs_3d_Ki_IC50_EC50):,}")
print(f"Kd + IC50 + EC50: {len(pairs_3d_Kd_IC50_EC50):,}")

pairs_2d_Ki_IC50 = set(ki_map.keys()) & set(ic50_map.keys())
pairs_2d_Kd_IC50 = set(kd_map.keys()) & set(ic50_map.keys())
pairs_2d_Ki_Kd = set(ki_map.keys()) & set(kd_map.keys())

print(f"\n{'='*70}")
print("SPECIFIC 2D COMBINATIONS (Most Common)")
print('='*70)
print(f"Ki + IC50:  {len(pairs_2d_Ki_IC50):,}")
print(f"Kd + IC50:  {len(pairs_2d_Kd_IC50):,}")
print(f"Ki + Kd:    {len(pairs_2d_Ki_Kd):,}")

print(f"\n{'='*70}")
