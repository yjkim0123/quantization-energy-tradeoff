#!/usr/bin/env python3
"""Temporal CV prediction with multiple models."""
import os
import json
import warnings
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Load data
df = pd.read_csv(os.path.join(DATA_DIR, 'model_ready.csv'))
with open(os.path.join(RESULTS_DIR, 'data_metadata.json')) as f:
    meta = json.load(f)

features = meta['features']
target = meta['target']

print(f"Dataset: {df.shape[0]} rows, {df['country'].nunique()} countries")
print(f"Features: {features}")
print(f"Target: {target}")

# === Models ===
models = {
    'Linear': Ridge(alpha=1.0),
    'SVR': SVR(kernel='rbf', C=10, epsilon=0.1),
    'RF': RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, 
                                  subsample=0.8, colsample_bytree=0.8, random_state=42),
    'LightGBM': lgb.LGBMRegressor(n_estimators=200, max_depth=8, learning_rate=0.1,
                                    subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1),
}

# === Temporal Cross-Validation ===
# Train on years <= T, predict T+1
# Use expanding window: train years 1990-T, test year T+1
years = sorted(df['year'].unique())
# Use test years from 2005 onwards (ensure enough training data)
test_years = [y for y in years if y >= 2005]

print(f"\nTemporal CV: {len(test_years)} test folds ({test_years[0]}-{test_years[-1]})")

results = {name: {'y_true': [], 'y_pred': [], 'years': []} for name in models}

for test_year in test_years:
    train = df[df['year'] < test_year].copy()
    test = df[df['year'] == test_year].copy()
    
    if len(test) == 0:
        continue
    
    X_train = train[features].values
    y_train = train[target].values
    X_test = test[features].values
    y_test = test[target].values
    
    # Scale for SVR and Linear
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    for name, model in models.items():
        if name in ['SVR', 'Linear']:
            model.fit(X_train_s, y_train)
            pred = model.predict(X_test_s)
        else:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
        
        results[name]['y_true'].extend(y_test.tolist())
        results[name]['y_pred'].extend(pred.tolist())
        results[name]['years'].extend([test_year] * len(y_test))

# === Compute metrics ===
metrics = {}
for name in models:
    y_true = np.array(results[name]['y_true'])
    y_pred = np.array(results[name]['y_pred'])
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 0.01))) * 100
    
    metrics[name] = {
        'RMSE': round(float(rmse), 4),
        'MAE': round(float(mae), 4),
        'R2': round(float(r2), 4),
        'MAPE': round(float(mape), 2),
        'n_predictions': len(y_true),
    }
    print(f"\n{name}: RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}, MAPE={mape:.1f}%")

# === Per-year metrics for best model ===
best_model_name = max(metrics, key=lambda k: metrics[k]['R2'])
print(f"\nBest model: {best_model_name} (R²={metrics[best_model_name]['R2']:.4f})")

yearly_metrics = {}
best_years = results[best_model_name]['years']
best_true = np.array(results[best_model_name]['y_true'])
best_pred = np.array(results[best_model_name]['y_pred'])

for y in sorted(set(best_years)):
    mask = np.array(best_years) == y
    yt = best_true[mask]
    yp = best_pred[mask]
    yearly_metrics[str(y)] = {
        'RMSE': round(float(np.sqrt(mean_squared_error(yt, yp))), 4),
        'MAE': round(float(mean_absolute_error(yt, yp)), 4),
        'R2': round(float(r2_score(yt, yp)), 4) if len(yt) > 1 else None,
        'n': int(len(yt)),
    }

# === Per income-group metrics ===
group_metrics = {}
# Reload to get income_group
df_all = pd.read_csv(os.path.join(DATA_DIR, 'model_ready.csv'))
# Build mapping
country_group = df_all.set_index(['iso_code', 'year'])['income_group'].to_dict()

# Retrain best model on all data up to 2019, predict 2020+
for group in ['High', 'Middle', 'Low']:
    mask_group = df_all['income_group'] == group
    df_group = df_all[mask_group]
    
    train_g = df_group[df_group['year'] < 2015]
    test_g = df_group[df_group['year'] >= 2015]
    
    if len(test_g) < 10 or len(train_g) < 10:
        continue
    
    X_tr = train_g[features].values
    y_tr = train_g[target].values
    X_te = test_g[features].values
    y_te = test_g[target].values
    
    if best_model_name == 'XGBoost':
        m = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.8, random_state=42)
    elif best_model_name == 'LightGBM':
        m = lgb.LGBMRegressor(n_estimators=200, max_depth=8, learning_rate=0.1,
                               subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
    else:
        m = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    
    m.fit(X_tr, y_tr)
    pred_g = m.predict(X_te)
    
    group_metrics[group] = {
        'RMSE': round(float(np.sqrt(mean_squared_error(y_te, pred_g))), 4),
        'MAE': round(float(mean_absolute_error(y_te, pred_g)), 4),
        'R2': round(float(r2_score(y_te, pred_g)), 4),
        'n_train': int(len(train_g)),
        'n_test': int(len(test_g)),
    }

# === Save ===
prediction_results = {
    'model_metrics': metrics,
    'best_model': best_model_name,
    'yearly_metrics': yearly_metrics,
    'group_metrics': group_metrics,
    'n_test_years': len(test_years),
    'test_year_range': [int(test_years[0]), int(test_years[-1])],
    'n_features': len(features),
}

with open(os.path.join(RESULTS_DIR, 'prediction_results.json'), 'w') as f:
    json.dump(prediction_results, f, indent=2)

# === Figures ===
# 1. Model comparison bar chart
fig, ax = plt.subplots(figsize=(10, 5))
model_names = list(metrics.keys())
r2_vals = [metrics[m]['R2'] for m in model_names]
colors = ['#2196F3' if m != best_model_name else '#FF5722' for m in model_names]
bars = ax.bar(model_names, r2_vals, color=colors, edgecolor='black', linewidth=0.5)
ax.set_ylabel('R² Score', fontsize=12)
ax.set_title('Model Comparison (Temporal Cross-Validation)', fontsize=14)
ax.set_ylim(min(0, min(r2_vals) - 0.05), 1.0)
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.3f}', ha='center', fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'model_comparison.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'model_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()

# 2. Actual vs Predicted scatter for best model
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(best_true, best_pred, alpha=0.15, s=8, c='steelblue')
max_val = max(best_true.max(), best_pred.max())
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=1.5, label='Perfect prediction')
ax.set_xlabel('Actual CO₂ per capita (tonnes)', fontsize=12)
ax.set_ylabel('Predicted CO₂ per capita (tonnes)', fontsize=12)
ax.set_title(f'{best_model_name}: Actual vs Predicted', fontsize=14)
ax.legend()
ax.set_xlim(0, min(max_val, 50))
ax.set_ylim(0, min(max_val, 50))
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'actual_vs_predicted.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'actual_vs_predicted.png'), dpi=300, bbox_inches='tight')
plt.close()

# 3. Yearly R² trend
fig, ax = plt.subplots(figsize=(10, 5))
yr_list = sorted([int(y) for y in yearly_metrics.keys()])
r2_by_year = [yearly_metrics[str(y)]['R2'] for y in yr_list if yearly_metrics[str(y)]['R2'] is not None]
yr_valid = [y for y in yr_list if yearly_metrics[str(y)]['R2'] is not None]
ax.plot(yr_valid, r2_by_year, 'o-', color='steelblue', linewidth=2, markersize=5)
ax.set_xlabel('Year', fontsize=12)
ax.set_ylabel('R² Score', fontsize=12)
ax.set_title(f'{best_model_name}: Yearly Prediction Performance', fontsize=14)
ax.axhline(y=metrics[best_model_name]['R2'], color='red', linestyle='--', alpha=0.5, label=f'Overall R²={metrics[best_model_name]["R2"]:.3f}')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'yearly_r2.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'yearly_r2.png'), dpi=300, bbox_inches='tight')
plt.close()

print(f"\nResults saved to {RESULTS_DIR}")
print(f"Figures saved to {FIGURES_DIR}")
print("\nDone!")
