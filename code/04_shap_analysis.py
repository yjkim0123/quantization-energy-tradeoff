#!/usr/bin/env python3
"""SHAP analysis: global, regional, temporal, interaction effects."""
import os
import json
import warnings
import pandas as pd
import numpy as np
import shap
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

# Nice feature names for display
feature_names = {
    'gdp_pc_log': 'GDP per capita (log)',
    'pop_log': 'Population (log)',
    'energy_pc_log': 'Energy per capita (log)',
    'renewables_pct': 'Renewables share (%)',
    'urban_pct': 'Urbanization (%)',
    'industry_pct': 'Industry share (%)',
    'trade_pct': 'Trade openness (%)',
}

# Train best model on all data pre-2020 for SHAP
train = df[df['year'] < 2020].copy()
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

# === SHAP explainer ===
print("Computing SHAP values...")
if best_model_name in ['XGBoost', 'LightGBM']:
    explainer = shap.TreeExplainer(model)
else:
    explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_train)

# === 1. Global SHAP ===
print("\n=== Global SHAP ===")
mean_abs_shap = np.abs(shap_values).mean(axis=0)
feature_importance = dict(zip(features, mean_abs_shap.tolist()))
sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)

print("Feature importance (mean |SHAP|):")
for feat, imp in sorted_features:
    print(f"  {feature_names.get(feat, feat)}: {imp:.4f}")

# Global SHAP figure - beeswarm
fig, ax = plt.subplots(figsize=(10, 6))
X_display = X_train.rename(columns=feature_names)
shap.summary_plot(shap_values, X_display, show=False, max_display=len(features))
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'shap_global_beeswarm.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'shap_global_beeswarm.png'), dpi=300, bbox_inches='tight')
plt.close()

# Global SHAP bar
fig, ax = plt.subplots(figsize=(8, 5))
shap.summary_plot(shap_values, X_display, plot_type='bar', show=False, max_display=len(features))
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'shap_global_bar.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'shap_global_bar.png'), dpi=300, bbox_inches='tight')
plt.close()

# === 2. Regional SHAP ===
print("\n=== Regional SHAP ===")
regional_shap = {}
for group in ['High', 'Middle', 'Low']:
    mask = train['income_group'] == group
    if mask.sum() < 10:
        continue
    group_shap = np.abs(shap_values[mask]).mean(axis=0)
    regional_shap[group] = {feat: round(float(val), 4) for feat, val in zip(features, group_shap)}
    
    print(f"\n{group}-income countries (n={mask.sum()}):")
    sorted_g = sorted(zip(features, group_shap), key=lambda x: x[1], reverse=True)
    for feat, imp in sorted_g[:5]:
        print(f"  {feature_names.get(feat, feat)}: {imp:.4f}")

# Regional comparison figure
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
for idx, (group, ax) in enumerate(zip(['High', 'Middle', 'Low'], axes)):
    if group not in regional_shap:
        continue
    vals = regional_shap[group]
    feat_names_display = [feature_names.get(f, f) for f in features]
    importances = [vals[f] for f in features]
    sorted_idx = np.argsort(importances)
    ax.barh([feat_names_display[i] for i in sorted_idx], 
            [importances[i] for i in sorted_idx], color=['#2196F3', '#FF9800', '#4CAF50'][idx])
    ax.set_title(f'{group}-Income Countries', fontsize=12)
    ax.set_xlabel('Mean |SHAP value|', fontsize=10)

plt.suptitle('Regional Feature Importance Comparison', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'shap_regional.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'shap_regional.png'), dpi=300, bbox_inches='tight')
plt.close()

# === 3. Temporal SHAP ===
print("\n=== Temporal SHAP ===")
temporal_shap = {}
epoch_years = {
    '2000': (1998, 2002),
    '2010': (2008, 2012),
    '2019': (2017, 2019),  # Use 2019 instead of 2020 (COVID distortion)
}

for epoch_name, (y_start, y_end) in epoch_years.items():
    mask = (train['year'] >= y_start) & (train['year'] <= y_end)
    if mask.sum() < 10:
        continue
    epoch_shap = np.abs(shap_values[mask]).mean(axis=0)
    temporal_shap[epoch_name] = {feat: round(float(val), 4) for feat, val in zip(features, epoch_shap)}
    
    print(f"\nEpoch ~{epoch_name} ({y_start}-{y_end}, n={mask.sum()}):")
    sorted_t = sorted(zip(features, epoch_shap), key=lambda x: x[1], reverse=True)
    for feat, imp in sorted_t[:5]:
        print(f"  {feature_names.get(feat, feat)}: {imp:.4f}")

# Temporal SHAP figure
fig, ax = plt.subplots(figsize=(10, 6))
epochs = sorted(temporal_shap.keys())
x = np.arange(len(features))
width = 0.25
colors_t = ['#2196F3', '#FF9800', '#4CAF50']

for i, epoch in enumerate(epochs):
    vals = [temporal_shap[epoch][f] for f in features]
    ax.bar(x + i * width, vals, width, label=f'~{epoch}', color=colors_t[i], edgecolor='black', linewidth=0.3)

ax.set_xticks(x + width)
ax.set_xticklabels([feature_names.get(f, f) for f in features], rotation=45, ha='right', fontsize=9)
ax.set_ylabel('Mean |SHAP value|', fontsize=12)
ax.set_title('Temporal Evolution of Feature Importance', fontsize=14)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'shap_temporal.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'shap_temporal.png'), dpi=300, bbox_inches='tight')
plt.close()

# === 4. SHAP Interaction Effects ===
print("\n=== SHAP Interaction Effects ===")
# Only compute for a subsample (expensive)
n_sample = min(500, len(X_train))
X_sample = X_train.sample(n=n_sample, random_state=42)

try:
    shap_interaction = explainer.shap_interaction_values(X_sample)
    
    # Mean absolute interaction
    mean_interaction = np.abs(shap_interaction).mean(axis=0)
    np.fill_diagonal(mean_interaction, 0)  # Remove self-interaction
    
    interaction_results = {}
    for i, f1 in enumerate(features):
        for j, f2 in enumerate(features):
            if i < j:
                key = f"{f1} × {f2}"
                interaction_results[key] = round(float(mean_interaction[i, j]), 4)
    
    # Top interactions
    sorted_interactions = sorted(interaction_results.items(), key=lambda x: x[1], reverse=True)
    print("\nTop 10 interactions:")
    for feat_pair, val in sorted_interactions[:10]:
        print(f"  {feat_pair}: {val:.4f}")
    
    # Interaction heatmap
    fig, ax = plt.subplots(figsize=(8, 7))
    display_names = [feature_names.get(f, f) for f in features]
    im = ax.imshow(mean_interaction, cmap='YlOrRd')
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(display_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(display_names, fontsize=9)
    plt.colorbar(im, label='Mean |SHAP interaction|')
    ax.set_title('SHAP Feature Interaction Effects', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'shap_interactions.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(FIGURES_DIR, 'shap_interactions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
except Exception as e:
    print(f"  Could not compute interactions: {e}")
    interaction_results = {}
    sorted_interactions = []

# === 5. Top feature SHAP dependence plots ===
top3_features = [f for f, _ in sorted_features[:3]]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for idx, (feat, ax) in enumerate(zip(top3_features, axes)):
    feat_idx = features.index(feat)
    shap.dependence_plot(feat_idx, shap_values, X_train, feature_names=[feature_names.get(f, f) for f in features],
                         ax=ax, show=False)
    ax.set_title(f'SHAP Dependence: {feature_names.get(feat, feat)}', fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'shap_dependence_top3.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'shap_dependence_top3.png'), dpi=300, bbox_inches='tight')
plt.close()

# === Save all SHAP results ===
shap_results = {
    'global_importance': {feat: round(float(imp), 4) for feat, imp in sorted_features},
    'global_importance_ranked': [feat for feat, _ in sorted_features],
    'regional_importance': regional_shap,
    'temporal_importance': temporal_shap,
    'top_interactions': dict(sorted_interactions[:10]) if sorted_interactions else {},
    'n_training_samples': int(len(X_train)),
    'model_used': best_model_name,
}

with open(os.path.join(RESULTS_DIR, 'shap_results.json'), 'w') as f:
    json.dump(shap_results, f, indent=2)

print(f"\nSHAP results saved to {RESULTS_DIR}/shap_results.json")
print("Done!")
