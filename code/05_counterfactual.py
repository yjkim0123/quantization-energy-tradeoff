#!/usr/bin/env python3
"""Counterfactual / what-if analysis for decarbonization pathways."""
import os
import json
import warnings
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')

# Load
df = pd.read_csv(os.path.join(DATA_DIR, 'model_ready.csv'))
with open(os.path.join(RESULTS_DIR, 'data_metadata.json')) as f:
    meta = json.load(f)
with open(os.path.join(RESULTS_DIR, 'prediction_results.json')) as f:
    pred_results = json.load(f)

features = meta['features']
target = meta['target']
best_model_name = pred_results['best_model']

# Train model
train = df[df['year'] < 2020]
X_train = train[features]
y_train = train[target]

if best_model_name == 'XGBoost':
    model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.8, random_state=42)
elif best_model_name == 'LightGBM':
    model = lgb.LGBMRegressor(n_estimators=200, max_depth=8, learning_rate=0.1,
                               subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
else:
    model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)

model.fit(X_train, y_train)

# === Select representative countries ===
# Use latest available year per country
target_countries = {
    'USA': 'United States',
    'CHN': 'China', 
    'IND': 'India',
    'DEU': 'Germany',
    'BRA': 'Brazil',
    'SAU': 'Saudi Arabia',
    'JPN': 'Japan',
    'KOR': 'South Korea',
    'GBR': 'United Kingdom',
    'ZAF': 'South Africa',
}

# Get latest row per country
latest = df.sort_values('year').groupby('iso_code').last().reset_index()

# === 1. Renewables increase scenario ===
print("=== Counterfactual: Renewables Increase ===")
renewables_scenarios = [10, 20, 30, 50]  # percentage points increase
counterfactual_results = {}

for iso, name in target_countries.items():
    country_data = latest[latest['iso_code'] == iso]
    if len(country_data) == 0:
        continue
    
    row = country_data[features].iloc[0:1].copy()
    baseline_pred = model.predict(row)[0]
    current_renewables = float(row['renewables_pct'].values[0]) if not pd.isna(row['renewables_pct'].values[0]) else 0
    
    scenario_results = {'baseline': round(float(baseline_pred), 3), 
                        'current_renewables': round(current_renewables, 1)}
    
    for increase in renewables_scenarios:
        modified = row.copy()
        new_val = min(current_renewables + increase, 100)
        modified['renewables_pct'] = new_val
        new_pred = model.predict(modified)[0]
        change_pct = (new_pred - baseline_pred) / baseline_pred * 100
        
        scenario_results[f'+{increase}pp'] = {
            'predicted_co2pc': round(float(new_pred), 3),
            'change_pct': round(float(change_pct), 2),
            'new_renewables': round(float(new_val), 1),
        }
    
    counterfactual_results[name] = scenario_results
    print(f"\n{name} (current renewables: {current_renewables:.1f}%, baseline CO2/cap: {baseline_pred:.2f}):")
    for inc in renewables_scenarios:
        key = f'+{inc}pp'
        if key in scenario_results:
            r = scenario_results[key]
            print(f"  +{inc}pp renewables → CO2/cap: {r['predicted_co2pc']:.2f} ({r['change_pct']:+.1f}%)")

# === 2. Energy efficiency scenario ===
print("\n\n=== Counterfactual: Energy Efficiency ===")
energy_scenarios = [-10, -20, -30]  # percentage decrease in energy per capita
energy_results = {}

for iso, name in target_countries.items():
    country_data = latest[latest['iso_code'] == iso]
    if len(country_data) == 0:
        continue
    
    row = country_data[features].iloc[0:1].copy()
    baseline_pred = model.predict(row)[0]
    current_energy = float(row['energy_pc_log'].values[0])
    
    e_results = {'baseline': round(float(baseline_pred), 3)}
    
    for decrease_pct in energy_scenarios:
        modified = row.copy()
        # Decrease the log energy by the proportional amount
        factor = 1 + decrease_pct / 100
        modified['energy_pc_log'] = np.log1p(np.expm1(current_energy) * factor)
        new_pred = model.predict(modified)[0]
        change_pct = (new_pred - baseline_pred) / baseline_pred * 100
        
        e_results[f'{decrease_pct}%'] = {
            'predicted_co2pc': round(float(new_pred), 3),
            'change_pct': round(float(change_pct), 2),
        }
    
    energy_results[name] = e_results

# === 3. Combined scenario: renewables + efficiency ===
print("\n\n=== Combined Scenario ===")
combined_results = {}

for iso, name in target_countries.items():
    country_data = latest[latest['iso_code'] == iso]
    if len(country_data) == 0:
        continue
    
    row = country_data[features].iloc[0:1].copy()
    baseline_pred = model.predict(row)[0]
    
    # Combined: +20pp renewables + 20% energy reduction
    modified = row.copy()
    current_renewables = float(row['renewables_pct'].values[0]) if not pd.isna(row['renewables_pct'].values[0]) else 0
    current_energy = float(row['energy_pc_log'].values[0])
    
    modified['renewables_pct'] = min(current_renewables + 20, 100)
    modified['energy_pc_log'] = np.log1p(np.expm1(current_energy) * 0.8)
    
    combined_pred = model.predict(modified)[0]
    change_pct = (combined_pred - baseline_pred) / baseline_pred * 100
    
    combined_results[name] = {
        'baseline': round(float(baseline_pred), 3),
        'combined_pred': round(float(combined_pred), 3),
        'change_pct': round(float(change_pct), 2),
    }
    print(f"{name}: {baseline_pred:.2f} → {combined_pred:.2f} ({change_pct:+.1f}%)")

# === Figures ===
# Counterfactual bar chart for selected countries
fig, ax = plt.subplots(figsize=(12, 6))
countries_plot = [name for name in target_countries.values() if name in counterfactual_results][:8]
x = np.arange(len(countries_plot))
width = 0.15
scenarios = ['+10pp', '+20pp', '+30pp', '+50pp']
colors_cf = ['#64B5F6', '#2196F3', '#1565C0', '#0D47A1']

for i, (scenario, color) in enumerate(zip(scenarios, colors_cf)):
    vals = []
    for country in countries_plot:
        if scenario in counterfactual_results.get(country, {}):
            vals.append(counterfactual_results[country][scenario]['change_pct'])
        else:
            vals.append(0)
    ax.bar(x + i * width, vals, width, label=f'Renewables {scenario}', color=color, edgecolor='black', linewidth=0.3)

ax.set_xticks(x + 1.5 * width)
ax.set_xticklabels(countries_plot, rotation=30, ha='right')
ax.set_ylabel('Change in CO₂ per capita (%)')
ax.set_title('Counterfactual: Impact of Renewable Energy Increase on Emissions')
ax.legend()
ax.axhline(y=0, color='black', linewidth=0.5)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'counterfactual_renewables.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'counterfactual_renewables.png'), dpi=300, bbox_inches='tight')
plt.close()

# Combined scenario
fig, ax = plt.subplots(figsize=(10, 6))
countries_comb = [c for c in countries_plot if c in combined_results]
baselines = [combined_results[c]['baseline'] for c in countries_comb]
combined_vals = [combined_results[c]['combined_pred'] for c in countries_comb]

x = np.arange(len(countries_comb))
ax.bar(x - 0.15, baselines, 0.3, label='Baseline', color='#FF7043', edgecolor='black', linewidth=0.3)
ax.bar(x + 0.15, combined_vals, 0.3, label='Combined scenario\n(+20pp renewables, -20% energy)', 
       color='#66BB6A', edgecolor='black', linewidth=0.3)
ax.set_xticks(x)
ax.set_xticklabels(countries_comb, rotation=30, ha='right')
ax.set_ylabel('CO₂ per capita (tonnes)')
ax.set_title('Decarbonization Pathway: Combined Scenario')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'counterfactual_combined.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'counterfactual_combined.png'), dpi=300, bbox_inches='tight')
plt.close()

# === Save ===
all_counterfactual = {
    'renewables_scenarios': counterfactual_results,
    'energy_efficiency_scenarios': energy_results,
    'combined_scenarios': combined_results,
    'model_used': best_model_name,
    'analysis_year': int(df['year'].max()),
}

with open(os.path.join(RESULTS_DIR, 'counterfactual_results.json'), 'w') as f:
    json.dump(all_counterfactual, f, indent=2)

print(f"\nCounterfactual results saved to {RESULTS_DIR}/counterfactual_results.json")
print("Done!")
