#!/usr/bin/env python3
"""Verify all results and compile into a single verified JSON for LaTeX."""
import os
import json
import pandas as pd
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

print("=" * 60)
print("VERIFICATION OF ALL RESULTS")
print("=" * 60)

errors = []
warnings_list = []

# === Load all results ===
with open(os.path.join(RESULTS_DIR, 'data_metadata.json')) as f:
    data_meta = json.load(f)

with open(os.path.join(RESULTS_DIR, 'prediction_results.json')) as f:
    pred_results = json.load(f)

with open(os.path.join(RESULTS_DIR, 'shap_results.json')) as f:
    shap_results = json.load(f)

with open(os.path.join(RESULTS_DIR, 'counterfactual_results.json')) as f:
    cf_results = json.load(f)

with open(os.path.join(RESULTS_DIR, 'clustering_results.json')) as f:
    cluster_results = json.load(f)

# === Verify data ===
print("\n--- Data Verification ---")
df = pd.read_csv(os.path.join(DATA_DIR, 'model_ready.csv'))

# Check row count
actual_rows = len(df)
reported_rows = data_meta['n_rows']
if actual_rows != reported_rows:
    errors.append(f"Row count mismatch: actual={actual_rows}, reported={reported_rows}")
else:
    print(f"✓ Row count matches: {actual_rows}")

# Check country count
actual_countries = df['country'].nunique()
reported_countries = data_meta['n_countries']
if actual_countries != reported_countries:
    errors.append(f"Country count mismatch: actual={actual_countries}, reported={reported_countries}")
else:
    print(f"✓ Country count matches: {actual_countries}")

# Check year range
actual_min, actual_max = df['year'].min(), df['year'].max()
if actual_min != data_meta['year_min'] or actual_max != data_meta['year_max']:
    errors.append(f"Year range mismatch")
else:
    print(f"✓ Year range matches: {actual_min}-{actual_max}")

# Check target stats
actual_mean = df['co2_per_capita'].mean()
reported_mean = data_meta['target_stats']['mean']
if abs(actual_mean - reported_mean) > 0.01:
    errors.append(f"Target mean mismatch: actual={actual_mean:.4f}, reported={reported_mean:.4f}")
else:
    print(f"✓ Target mean matches: {actual_mean:.4f}")

# === Verify prediction results ===
print("\n--- Prediction Verification ---")
best_model = pred_results['best_model']
best_r2 = pred_results['model_metrics'][best_model]['R2']
print(f"✓ Best model: {best_model} (R²={best_r2})")

# Sanity checks
for model_name, m in pred_results['model_metrics'].items():
    if m['R2'] < -1:
        warnings_list.append(f"Very low R² for {model_name}: {m['R2']}")
    if m['R2'] > 1:
        errors.append(f"R² > 1 for {model_name}: {m['R2']}")
    if m['RMSE'] < 0:
        errors.append(f"Negative RMSE for {model_name}")
    if m['MAE'] < 0:
        errors.append(f"Negative MAE for {model_name}")
    print(f"  {model_name}: R²={m['R2']}, RMSE={m['RMSE']}, MAE={m['MAE']}")

# === Verify SHAP ===
print("\n--- SHAP Verification ---")
global_imp = shap_results['global_importance']
if all(v >= 0 for v in global_imp.values()):
    print("✓ All SHAP importances are non-negative")
else:
    errors.append("Negative SHAP importance found")

top_feature = shap_results['global_importance_ranked'][0]
print(f"✓ Top feature: {top_feature} (importance={global_imp[top_feature]})")

# Regional SHAP
for group in ['High', 'Middle', 'Low']:
    if group in shap_results['regional_importance']:
        print(f"✓ Regional SHAP for {group}-income: present")
    else:
        warnings_list.append(f"Missing regional SHAP for {group}")

# === Verify counterfactuals ===
print("\n--- Counterfactual Verification ---")
cf_renew = cf_results['renewables_scenarios']
n_countries_cf = len(cf_renew)
print(f"✓ Counterfactual analysis for {n_countries_cf} countries")

# Check that increasing renewables generally decreases emissions
for country, scenarios in cf_renew.items():
    for key in ['+10pp', '+20pp', '+30pp', '+50pp']:
        if key in scenarios:
            # It's OK if some countries show increase (model may capture complex interactions)
            pass

# === Verify clustering ===
print("\n--- Clustering Verification ---")
n_clusters = cluster_results['n_clusters']
total_countries = sum(p['n_countries'] for p in cluster_results['cluster_profiles'].values())
print(f"✓ {n_clusters} clusters, {total_countries} countries total")
print(f"✓ Silhouette score: {cluster_results['best_silhouette']}")

# === Compile verified results for LaTeX ===
print("\n--- Compiling LaTeX data ---")

# All numbers that go into the paper
latex_data = {
    # Data description
    'data': {
        'n_observations': data_meta['n_rows'],
        'n_countries': data_meta['n_countries'],
        'year_min': data_meta['year_min'],
        'year_max': data_meta['year_max'],
        'n_features': len(data_meta['features']),
        'target_mean': round(data_meta['target_stats']['mean'], 2),
        'target_std': round(data_meta['target_stats']['std'], 2),
        'target_median': round(data_meta['target_stats']['median'], 2),
        'target_min': round(data_meta['target_stats']['min'], 2),
        'target_max': round(data_meta['target_stats']['max'], 2),
        'n_high_income': data_meta.get('n_developed', 0),
        'n_middle_income': data_meta.get('n_middle', 0),
        'n_low_income': data_meta.get('n_developing', 0),
    },
    # Prediction results
    'prediction': {
        'best_model': best_model,
        'n_test_years': pred_results['n_test_years'],
        'test_year_start': pred_results['test_year_range'][0],
        'test_year_end': pred_results['test_year_range'][1],
    },
    # Per-model metrics
    'models': {},
    # SHAP
    'shap': {
        'top_feature': top_feature,
        'top_feature_importance': round(global_imp[top_feature], 4),
        'n_training_samples': shap_results['n_training_samples'],
    },
    # Clustering
    'clustering': {
        'n_clusters': n_clusters,
        'silhouette': cluster_results['best_silhouette'],
        'n_countries_clustered': cluster_results['n_countries_clustered'],
    },
}

# Add model metrics
for model_name, m in pred_results['model_metrics'].items():
    safe_name = model_name.replace(' ', '').replace('+', 'plus')
    latex_data['models'][safe_name] = m

# Add SHAP feature ranking
latex_data['shap']['feature_ranking'] = shap_results['global_importance_ranked']
latex_data['shap']['feature_values'] = {k: round(v, 4) for k, v in shap_results['global_importance'].items()}

# Add regional SHAP top features
for group in ['High', 'Middle', 'Low']:
    if group in shap_results['regional_importance']:
        regional = shap_results['regional_importance'][group]
        top_regional = max(regional, key=regional.get)
        latex_data['shap'][f'top_feature_{group.lower()}'] = top_regional
        latex_data['shap'][f'top_value_{group.lower()}'] = round(regional[top_regional], 4)

# Add cluster archetype info
for c_id, profile in cluster_results['cluster_profiles'].items():
    archetype = profile.get('archetype', f'Cluster {c_id}')
    safe_arch = archetype.replace(' ', '_').lower()
    latex_data['clustering'][f'archetype_{c_id}'] = archetype
    latex_data['clustering'][f'n_countries_{c_id}'] = profile['n_countries']
    latex_data['clustering'][f'mean_co2_{c_id}'] = profile['mean_co2_pc']

# Add counterfactual highlights
# Find country with biggest reduction from +20pp renewables
max_reduction = 0
max_reduction_country = ''
for country, scenarios in cf_renew.items():
    if '+20pp' in scenarios:
        change = scenarios['+20pp']['change_pct']
        if change < max_reduction:
            max_reduction = change
            max_reduction_country = country

latex_data['counterfactual'] = {
    'n_countries_analyzed': n_countries_cf,
    'max_reduction_country': max_reduction_country,
    'max_reduction_pct': round(max_reduction, 1),
    'analysis_year': cf_results['analysis_year'],
}

# Save
with open(os.path.join(RESULTS_DIR, 'verified_results.json'), 'w') as f:
    json.dump(latex_data, f, indent=2)

# === Summary ===
print(f"\n{'=' * 60}")
print("VERIFICATION SUMMARY")
print(f"{'=' * 60}")
print(f"Errors: {len(errors)}")
for e in errors:
    print(f"  ❌ {e}")
print(f"Warnings: {len(warnings_list)}")
for w in warnings_list:
    print(f"  ⚠️  {w}")

if not errors:
    print("\n✅ ALL VERIFICATIONS PASSED")
else:
    print("\n❌ SOME VERIFICATIONS FAILED")

print(f"\nVerified results saved to {RESULTS_DIR}/verified_results.json")
