#!/usr/bin/env python3
"""Merge OWID + World Bank data, clean, feature engineering."""
import os
import json
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# === Load data ===
print("Loading OWID data...")
owid = pd.read_csv(os.path.join(DATA_DIR, 'owid-co2-data.csv'))

print("Loading World Bank data...")
wb = pd.read_csv(os.path.join(DATA_DIR, 'world_bank_data.csv'))

# === Filter OWID ===
# Remove aggregates (continents, world, income groups)
aggregates = owid[owid['iso_code'].isna()]['country'].unique().tolist()
# Also remove entries that are clearly not countries
non_countries = ['World', 'Africa', 'Asia', 'Europe', 'North America', 'South America',
                 'Oceania', 'European Union (27)', 'European Union (28)',
                 'High-income countries', 'Low-income countries',
                 'Lower-middle-income countries', 'Upper-middle-income countries',
                 'Asia (excl. China and India)', 'Europe (excl. EU-27)',
                 'Europe (excl. EU-28)', 'North America (excl. USA)',
                 'International transport']
owid_countries = owid[~owid['country'].isin(non_countries)].copy()
owid_countries = owid_countries[owid_countries['iso_code'].notna()].copy()

# Focus on 1990-2022 (good data coverage)
owid_countries = owid_countries[(owid_countries['year'] >= 1990) & (owid_countries['year'] <= 2022)]

print(f"OWID filtered: {owid_countries.shape[0]} rows, {owid_countries['country'].nunique()} countries")

# === Merge with World Bank ===
merged = owid_countries.merge(wb, on=['iso_code', 'year'], how='left')
print(f"Merged: {merged.shape[0]} rows")

# === Feature Selection ===
# Target variable
target = 'co2_per_capita'

# OWID has 'gdp' (total), not per-capita — compute it
if 'gdp' in merged.columns and 'population' in merged.columns:
    merged['gdp_per_capita_owid'] = merged['gdp'] / merged['population']
else:
    merged['gdp_per_capita_owid'] = np.nan

# Create consolidated features using OWID first, WB as fallback
merged['gdp_pc'] = merged['gdp_per_capita_owid'].fillna(merged.get('gdp_per_capita_wb', np.nan))
merged['pop'] = merged['population'].fillna(merged.get('population_wb', np.nan))
merged['energy_pc'] = merged['energy_per_capita'].fillna(merged.get('energy_per_capita_wb', np.nan))
merged['renewables_pct'] = merged.get('renewables_share_wb', np.nan)
merged['urban_pct'] = merged.get('urbanization_wb', np.nan)
merged['industry_pct'] = merged.get('industry_va_share_wb', np.nan)
merged['trade_pct'] = merged.get('trade_openness_wb', np.nan)

# Final feature set
features = ['gdp_pc', 'pop', 'energy_pc', 'renewables_pct', 
            'urban_pct', 'industry_pct', 'trade_pct']

# Also keep sectoral features for decomposition
sectoral = ['cement_co2_per_capita', 'coal_co2_per_capita', 
            'gas_co2_per_capita', 'oil_co2_per_capita', 'flaring_co2_per_capita']

all_cols = ['country', 'iso_code', 'year', target] + features + sectoral

df = merged[all_cols].copy()

# === Clean ===
# Drop rows where target is missing
df = df.dropna(subset=[target])

# Drop rows where all features are missing
df = df.dropna(subset=features, how='all')

# Log-transform skewed features
for col in ['gdp_pc', 'pop', 'energy_pc']:
    df[f'{col}_log'] = np.log1p(df[col])

# Update feature list
features_final = [f + '_log' if f in ['gdp_pc', 'pop', 'energy_pc'] else f 
                  for f in features]

# === Country classification for regional analysis ===
# Simple classification based on income (GDP per capita threshold)
gdp_median_2019 = df[df['year'] == 2019]['gdp_pc'].median()
country_gdp = df.groupby('iso_code')['gdp_pc'].median()
developed = country_gdp[country_gdp >= country_gdp.quantile(0.75)].index.tolist()
developing = country_gdp[country_gdp < country_gdp.quantile(0.25)].index.tolist()
middle = country_gdp[(country_gdp >= country_gdp.quantile(0.25)) & 
                      (country_gdp < country_gdp.quantile(0.75))].index.tolist()

df['income_group'] = 'Middle'
df.loc[df['iso_code'].isin(developed), 'income_group'] = 'High'
df.loc[df['iso_code'].isin(developing), 'income_group'] = 'Low'

# === Drop rows with missing features for modeling ===
df_model = df.dropna(subset=features_final).copy()

print(f"\nFinal dataset for modeling:")
print(f"  Rows: {df_model.shape[0]}")
print(f"  Countries: {df_model['country'].nunique()}")
print(f"  Years: {df_model['year'].min()} - {df_model['year'].max()}")
print(f"  Features: {features_final}")
print(f"  Target: {target}")
print(f"  Income groups: {df_model['income_group'].value_counts().to_dict()}")

# === Save ===
df.to_csv(os.path.join(DATA_DIR, 'merged_full.csv'), index=False)
df_model.to_csv(os.path.join(DATA_DIR, 'model_ready.csv'), index=False)

# Save metadata
metadata = {
    'n_rows': int(df_model.shape[0]),
    'n_countries': int(df_model['country'].nunique()),
    'year_min': int(df_model['year'].min()),
    'year_max': int(df_model['year'].max()),
    'features': features_final,
    'target': target,
    'n_developed': len(developed),
    'n_developing': len(developing),
    'n_middle': len(middle),
    'income_groups': df_model['income_group'].value_counts().to_dict(),
    'missing_pct': {col: float(df_model[col].isna().mean() * 100) for col in features_final},
    'target_stats': {
        'mean': float(df_model[target].mean()),
        'std': float(df_model[target].std()),
        'min': float(df_model[target].min()),
        'max': float(df_model[target].max()),
        'median': float(df_model[target].median()),
    }
}

with open(os.path.join(RESULTS_DIR, 'data_metadata.json'), 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"\nSaved metadata to results/data_metadata.json")
print(f"Target stats: mean={metadata['target_stats']['mean']:.2f}, "
      f"std={metadata['target_stats']['std']:.2f}")
