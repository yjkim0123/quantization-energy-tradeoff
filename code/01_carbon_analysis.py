#!/usr/bin/env python3
"""
Carbon Crossover Analysis
- Per-output carbon footprint across modalities and hardware
- Country-specific carbon intensity analysis
- Carbon crossover detection (energy-optimal ≠ carbon-optimal)
"""
import pandas as pd
import numpy as np
import json
import os

# Load data
df = pd.read_csv(os.path.expanduser("~/Documents/project_carbon/data/all_raw_data.csv"))
print(f"Total rows: {len(df)}")
print(f"Columns: {list(df.columns)}")
print(f"Platforms: {df['platform'].unique()}")
print(f"Modalities: {df['modality'].unique()}")
print(f"Models: {df['model'].unique()}")
print()

# Country carbon intensity (gCO2/kWh) - IEA 2023 data
CARBON_INTENSITY = {
    'France': 56,      # Nuclear dominant
    'Sweden': 41,      # Hydro + nuclear
    'Norway': 29,      # Hydro
    'Canada': 120,     # Hydro + gas
    'EU_avg': 230,     # Mixed
    'USA': 370,        # Gas + coal + renewables
    'Japan': 450,      # LNG + coal
    'South_Korea': 440, # Coal + LNG
    'China': 555,      # Coal dominant
    'India': 710,      # Coal dominant
    'Poland': 640,     # Coal
    'Australia': 510,  # Coal + gas
}

# Hardware TDP for context
HARDWARE_TDP = {
    'Mac M2 Ultra': 22,   # Edge SoC (actually might be different)
    'A100': 400,
    'H100': 700
}

# ============================================================
# 1. Per-output carbon by modality, hardware, country
# ============================================================
print("=" * 60)
print("1. MEAN ENERGY PER MODALITY × HARDWARE")
print("=" * 60)

energy_summary = df.groupby(['platform', 'modality']).agg(
    mean_energy_j=('total_energy_j', 'mean'),
    std_energy_j=('total_energy_j', 'std'),
    count=('total_energy_j', 'count'),
    mean_time_s=('generation_time_s', 'mean')
).reset_index()

print(energy_summary.to_string(index=False))
print()

# Convert J to kWh: 1 kWh = 3,600,000 J
energy_summary['mean_energy_kwh'] = energy_summary['mean_energy_j'] / 3_600_000

# ============================================================
# 2. Carbon footprint per country × hardware × modality
# ============================================================
print("=" * 60)
print("2. CARBON FOOTPRINT (gCO2) PER OUTPUT")
print("=" * 60)

carbon_results = []
for _, row in energy_summary.iterrows():
    for country, intensity in CARBON_INTENSITY.items():
        gco2 = row['mean_energy_kwh'] * intensity
        carbon_results.append({
            'platform': row['platform'],
            'modality': row['modality'],
            'country': country,
            'carbon_intensity_gCO2_per_kWh': intensity,
            'mean_energy_j': row['mean_energy_j'],
            'mean_energy_kwh': row['mean_energy_kwh'],
            'gCO2_per_output': gco2,
            'count': row['count']
        })

carbon_df = pd.DataFrame(carbon_results)

# Show for South Korea
print("\n--- South Korea (440 gCO2/kWh) ---")
kr = carbon_df[carbon_df['country'] == 'South_Korea'].pivot_table(
    values='gCO2_per_output', index='modality', columns='platform'
)
print(kr.to_string())

print("\n--- France (56 gCO2/kWh) ---")
fr = carbon_df[carbon_df['country'] == 'France'].pivot_table(
    values='gCO2_per_output', index='modality', columns='platform'
)
print(fr.to_string())

print("\n--- India (710 gCO2/kWh) ---")
ind = carbon_df[carbon_df['country'] == 'India'].pivot_table(
    values='gCO2_per_output', index='modality', columns='platform'
)
print(ind.to_string())

# ============================================================
# 3. Carbon Crossover Detection
# ============================================================
print("\n" + "=" * 60)
print("3. CARBON CROSSOVER ANALYSIS")
print("   Where energy-optimal ≠ carbon-optimal?")
print("=" * 60)

# For each modality × configuration, find energy-optimal and carbon-optimal hardware
config_energy = df.groupby(['modality', 'model', 'configuration', 'platform']).agg(
    mean_energy_j=('total_energy_j', 'mean')
).reset_index()

crossover_findings = []
for (mod, model, config), grp in config_energy.groupby(['modality', 'model', 'configuration']):
    if len(grp) < 2:
        continue
    
    # Energy-optimal platform
    energy_best = grp.loc[grp['mean_energy_j'].idxmin()]
    energy_best_platform = energy_best['platform']
    
    for country, intensity in CARBON_INTENSITY.items():
        grp_copy = grp.copy()
        grp_copy['gCO2'] = (grp_copy['mean_energy_j'] / 3_600_000) * intensity
        carbon_best = grp_copy.loc[grp_copy['gCO2'].idxmin()]
        carbon_best_platform = carbon_best['platform']
        
        if energy_best_platform != carbon_best_platform:
            crossover_findings.append({
                'modality': mod,
                'model': model,
                'configuration': config,
                'country': country,
                'energy_optimal': energy_best_platform,
                'carbon_optimal': carbon_best_platform,
                'energy_diff_pct': (energy_best['mean_energy_j'] / carbon_best['mean_energy_j'] - 1) * 100
            })

crossover_df = pd.DataFrame(crossover_findings)
if len(crossover_df) > 0:
    print(f"\nCrossover cases found: {len(crossover_df)}")
    print(crossover_df.groupby(['modality', 'country']).size().unstack(fill_value=0))
else:
    print("\nNo crossover cases found (energy-optimal = carbon-optimal for all)")
    print("This means the carbon analysis amplifies but doesn't reverse energy rankings")

# ============================================================
# 4. Carbon Ratio Analysis (Edge/GPU ratio varies by country?)
# ============================================================
print("\n" + "=" * 60)
print("4. EDGE/GPU CARBON RATIO BY COUNTRY")
print("=" * 60)

# The ratio of edge vs GPU carbon should be the SAME as energy ratio
# because carbon = energy × constant_per_country
# So crossover won't happen just from country differences!
# The crossover needs: different power measurement scope (Mac = system, GPU = board only)
# + country factor could shift the breakeven if we add system overhead to GPU

# Let's check the actual energy ratios
for mod in df['modality'].unique():
    mod_data = df[df['modality'] == mod]
    platforms = mod_data['platform'].unique()
    print(f"\n{mod}:")
    for p in platforms:
        mean_e = mod_data[mod_data['platform'] == p]['total_energy_j'].mean()
        print(f"  {p}: {mean_e:.1f} J")

# ============================================================
# 5. Adjusted Carbon Analysis (GPU + system overhead)
# ============================================================
print("\n" + "=" * 60)
print("5. ADJUSTED CARBON (GPU + 40% system overhead)")
print("=" * 60)

# Mac measures whole system, GPU measures board only
# Add 20%, 40%, 60% overhead to GPU for system-level comparison
overhead_factors = [1.0, 1.2, 1.4, 1.6]

for mod in sorted(df['modality'].unique()):
    print(f"\n--- {mod} ---")
    mod_data = config_energy[config_energy['modality'] == mod]
    
    for (model, config), grp in mod_data.groupby(['model', 'configuration']):
        mac_row = grp[grp['platform'].str.contains('Mac')]
        gpu_rows = grp[~grp['platform'].str.contains('Mac')]
        
        if len(mac_row) == 0 or len(gpu_rows) == 0:
            continue
            
        mac_energy = mac_row['mean_energy_j'].values[0]
        
        for _, gpu_row in gpu_rows.iterrows():
            gpu_energy = gpu_row['mean_energy_j']
            ratio_raw = mac_energy / gpu_energy
            
            # With overhead, GPU energy increases
            for oh in overhead_factors:
                adjusted_gpu = gpu_energy * oh
                ratio_adj = mac_energy / adjusted_gpu
                
            print(f"  {config} | Mac: {mac_energy:.0f}J | {gpu_row['platform']}: {gpu_energy:.0f}J | "
                  f"Ratio(Mac/GPU): {ratio_raw:.2f}x | "
                  f"w/40% OH: {mac_energy/(gpu_energy*1.4):.2f}x")

# ============================================================
# 6. Per-output equivalents (intuitive comparisons)
# ============================================================
print("\n" + "=" * 60)
print("6. INTUITIVE COMPARISONS (South Korea)")
print("=" * 60)

SMARTPHONE_CHARGE_WH = 15  # ~15 Wh for typical smartphone
LED_HOUR_WH = 10  # 10W LED bulb for 1 hour
GOOGLE_SEARCH_J = 0.3 * 3600  # ~0.3 Wh per Google search = 1080 J
EV_KM_WH = 150  # ~150 Wh per km for EV

kr_intensity = 440  # gCO2/kWh

for mod in sorted(df['modality'].unique()):
    mod_data = df[df['modality'] == mod]
    for platform in sorted(mod_data['platform'].unique()):
        plat_data = mod_data[mod_data['platform'] == platform]
        mean_j = plat_data['total_energy_j'].mean()
        mean_wh = mean_j / 3600
        gco2 = (mean_j / 3_600_000) * kr_intensity
        
        smartphone_fraction = mean_wh / SMARTPHONE_CHARGE_WH
        google_searches = mean_j / GOOGLE_SEARCH_J
        
        print(f"{mod:8s} | {platform:15s} | {mean_j:8.1f} J | {mean_wh:6.2f} Wh | "
              f"{gco2:.4f} gCO2 | = {smartphone_fraction:.4f} phone charges | "
              f"= {google_searches:.1f} Google searches")

# Save results
results = {
    'energy_summary': energy_summary.to_dict(orient='records'),
    'carbon_intensity_sources': CARBON_INTENSITY,
    'crossover_count': len(crossover_df) if len(crossover_df) > 0 else 0,
}

os.makedirs(os.path.expanduser("~/Documents/project_carbon/results"), exist_ok=True)
with open(os.path.expanduser("~/Documents/project_carbon/results/carbon_analysis.json"), 'w') as f:
    json.dump(results, f, indent=2, default=str)

print("\n\nResults saved to results/carbon_analysis.json")
