#!/usr/bin/env python3
"""
Cross-Country Carbon Crossover: 
Edge in high-carbon country vs GPU in low-carbon country
"""
import pandas as pd
import numpy as np

df = pd.read_csv("/Users/yongjun_kim/Documents/project_carbon/data/all_raw_data.csv")

CARBON = {
    'Norway': 29, 'Sweden': 41, 'France': 56, 'Canada': 120,
    'EU_avg': 230, 'USA': 370, 'South_Korea': 440,
    'Australia': 510, 'China': 555, 'Poland': 640, 'India': 710
}

# Get mean energy per platform × modality
energy = df.groupby(['platform', 'modality'])['total_energy_j'].mean().reset_index()

print("=" * 70)
print("CROSS-COUNTRY CARBON CROSSOVER")
print("Edge device in HIGH-carbon grid vs GPU in LOW-carbon grid")
print("=" * 70)

# Key comparisons
comparisons = [
    # (edge_platform, gpu_platform, modality_filter)
    ('Mac M2 Ultra', 'NVIDIA A100', None),
    ('Mac M2 Ultra', 'NVIDIA H100', None),
]

for edge_p, gpu_p, _ in comparisons:
    print(f"\n{'='*70}")
    print(f"  {edge_p} vs {gpu_p}")
    print(f"{'='*70}")
    
    for mod in ['text', 'image', 'video', 'music']:
        edge_row = energy[(energy['platform'] == edge_p) & (energy['modality'] == mod)]
        gpu_row = energy[(energy['platform'] == gpu_p) & (energy['modality'] == mod)]
        
        if len(edge_row) == 0 or len(gpu_row) == 0:
            continue
            
        edge_j = edge_row['total_energy_j'].values[0]
        gpu_j = gpu_row['total_energy_j'].values[0]
        energy_ratio = edge_j / gpu_j
        
        print(f"\n  [{mod.upper()}] Edge: {edge_j:.0f}J | GPU: {gpu_j:.0f}J | Energy ratio: {energy_ratio:.2f}x")
        
        # For each high-carbon country (edge location)
        for hc_name, hc_val in sorted(CARBON.items(), key=lambda x: x[1], reverse=True):
            edge_carbon = (edge_j / 3_600_000) * hc_val
            
            # Find which low-carbon countries make GPU cheaper
            for lc_name, lc_val in sorted(CARBON.items(), key=lambda x: x[1]):
                gpu_carbon = (gpu_j / 3_600_000) * lc_val
                
                if gpu_carbon < edge_carbon and energy_ratio < 1.0:
                    # GPU uses MORE energy but LESS carbon due to location
                    print(f"    🔄 CROSSOVER: {edge_p}@{hc_name}({hc_val}) = {edge_carbon:.4f} gCO2 "
                          f"> {gpu_p}@{lc_name}({lc_val}) = {gpu_carbon:.4f} gCO2 "
                          f"| GPU wins despite {1/energy_ratio:.1f}x more energy!")
                    break  # Just show first crossover

print("\n\n" + "=" * 70)
print("KEY FINDING: Location × Hardware Interaction")
print("=" * 70)

# Calculate: maximum carbon variation for same task
print("\n--- Maximum carbon variation for same output ---")
for mod in ['text', 'image', 'video', 'music']:
    mod_energy = energy[energy['modality'] == mod]
    
    # Best case: most efficient HW in cleanest grid
    best_hw = mod_energy.loc[mod_energy['total_energy_j'].idxmin()]
    best_carbon = (best_hw['total_energy_j'] / 3_600_000) * min(CARBON.values())
    
    # Worst case: least efficient HW in dirtiest grid
    worst_hw = mod_energy.loc[mod_energy['total_energy_j'].idxmax()]
    worst_carbon = (worst_hw['total_energy_j'] / 3_600_000) * max(CARBON.values())
    
    ratio = worst_carbon / best_carbon
    
    print(f"\n  {mod.upper()}:")
    print(f"    BEST:  {best_hw['platform']} in Norway(29) = {best_carbon:.6f} gCO2")
    print(f"    WORST: {worst_hw['platform']} in India(710) = {worst_carbon:.6f} gCO2")
    print(f"    RATIO: {ratio:.0f}× difference for SAME output!")

# Location vs Hardware contribution
print("\n\n--- Decomposition: Location effect vs Hardware effect ---")
for mod in ['text', 'image', 'video', 'music']:
    mod_energy = energy[energy['modality'] == mod]
    
    hw_range = mod_energy['total_energy_j'].max() / mod_energy['total_energy_j'].min()
    loc_range = max(CARBON.values()) / min(CARBON.values())  # 710/29 = 24.5x
    total_range = hw_range * loc_range
    
    hw_pct = (np.log(hw_range) / np.log(total_range)) * 100
    loc_pct = (np.log(loc_range) / np.log(total_range)) * 100
    
    print(f"  {mod.upper()}: Hardware {hw_range:.1f}× | Location {loc_range:.1f}× | "
          f"Total {total_range:.0f}× | HW contributes {hw_pct:.0f}%, Location {loc_pct:.0f}%")

