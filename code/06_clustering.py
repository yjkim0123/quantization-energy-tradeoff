#!/usr/bin/env python3
"""Country clustering by emission profiles — emission archetypes."""
import os
import json
import warnings
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings('ignore')

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')

# Load
df = pd.read_csv(os.path.join(DATA_DIR, 'model_ready.csv'))
with open(os.path.join(RESULTS_DIR, 'data_metadata.json')) as f:
    meta = json.load(f)

features = meta['features']
target = meta['target']

# Use recent data for clustering (2015-2022 average)
recent = df[df['year'] >= 2015].copy()

# Aggregate by country
cluster_features = features + [target, 
    'cement_co2_per_capita', 'coal_co2_per_capita', 
    'gas_co2_per_capita', 'oil_co2_per_capita']

# Keep only available columns
cluster_features = [f for f in cluster_features if f in recent.columns]

country_agg = recent.groupby(['country', 'iso_code'])[cluster_features].mean().reset_index()
country_agg = country_agg.dropna(subset=cluster_features)

print(f"Countries for clustering: {len(country_agg)}")

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(country_agg[cluster_features])

# === Find optimal k ===
silhouette_scores = {}
inertias = {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    silhouette_scores[k] = round(float(sil), 4)
    inertias[k] = float(km.inertia_)
    print(f"k={k}: silhouette={sil:.4f}")

best_k = max(silhouette_scores, key=silhouette_scores.get)
print(f"\nBest k: {best_k} (silhouette={silhouette_scores[best_k]:.4f})")

# If best_k is 2 (too few), try the next best
if best_k == 2:
    scores_no2 = {k: v for k, v in silhouette_scores.items() if k > 2}
    if scores_no2:
        alt_k = max(scores_no2, key=scores_no2.get)
        if silhouette_scores[alt_k] > 0.2:  # reasonable threshold
            best_k = alt_k
            print(f"Using k={best_k} for more granularity (silhouette={silhouette_scores[best_k]:.4f})")

# Use k=4 if best_k results in poor differentiation, or stick with best_k
final_k = min(best_k, 6)  # Cap at 6
if final_k < 3:
    final_k = 4

# Final clustering
km = KMeans(n_clusters=final_k, random_state=42, n_init=10)
country_agg['cluster'] = km.fit_predict(X_scaled)

# === Characterize clusters ===
print(f"\n=== Cluster Characteristics (k={final_k}) ===")
cluster_profiles = {}
for c in range(final_k):
    cluster_data = country_agg[country_agg['cluster'] == c]
    profile = {
        'n_countries': int(len(cluster_data)),
        'countries': cluster_data['country'].tolist()[:15],  # sample
        'mean_co2_pc': round(float(cluster_data[target].mean()), 2),
        'mean_gdp_pc_log': round(float(cluster_data['gdp_pc_log'].mean()), 2),
        'mean_energy_pc_log': round(float(cluster_data['energy_pc_log'].mean()), 2),
    }
    
    # Add feature means
    for feat in cluster_features:
        profile[f'mean_{feat}'] = round(float(cluster_data[feat].mean()), 4)
    
    cluster_profiles[str(c)] = profile
    
    # Determine archetype name based on characteristics
    co2_level = cluster_data[target].mean()
    gdp_level = cluster_data['gdp_pc_log'].mean()
    
    print(f"\nCluster {c} ({len(cluster_data)} countries):")
    print(f"  CO2/cap: {co2_level:.2f}, GDP/cap(log): {gdp_level:.2f}")
    print(f"  Sample: {', '.join(cluster_data['country'].tolist()[:8])}")

# Name archetypes based on characteristics
archetype_naming = {}
cluster_co2 = {c: cluster_profiles[str(c)]['mean_co2_pc'] for c in range(final_k)}
sorted_clusters = sorted(cluster_co2.items(), key=lambda x: x[1])

archetype_labels = []
for rank, (c, co2) in enumerate(sorted_clusters):
    n = cluster_profiles[str(c)]['n_countries']
    if rank == 0:
        label = 'Low Emission Developing'
    elif rank == len(sorted_clusters) - 1:
        label = 'High Emission Industrial'
    elif rank == len(sorted_clusters) - 2:
        label = 'Fossil Fuel Dependent'
    else:
        label = 'Transitioning Economies'
    archetype_naming[str(c)] = label
    cluster_profiles[str(c)]['archetype'] = label
    archetype_labels.append((c, label))
    print(f"\nArchetype: {label} (Cluster {c})")
    print(f"  Mean CO2/cap: {co2:.2f}, N={n}")

# === PCA for visualization ===
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
explained_var = pca.explained_variance_ratio_

country_agg['pca1'] = X_pca[:, 0]
country_agg['pca2'] = X_pca[:, 1]

# === Figures ===
# 1. PCA scatter with clusters
fig, ax = plt.subplots(figsize=(12, 8))
colors_cluster = plt.cm.Set2(np.linspace(0, 1, final_k))
for c in range(final_k):
    mask = country_agg['cluster'] == c
    label = cluster_profiles[str(c)].get('archetype', f'Cluster {c}')
    ax.scatter(country_agg.loc[mask, 'pca1'], country_agg.loc[mask, 'pca2'],
               c=[colors_cluster[c]], s=40, alpha=0.7, label=f'{label} (n={mask.sum()})',
               edgecolors='black', linewidth=0.3)
    
    # Label some prominent countries
    prominent = country_agg.loc[mask].nlargest(3, target)
    for _, row in prominent.iterrows():
        ax.annotate(row['iso_code'], (row['pca1'], row['pca2']), fontsize=7, alpha=0.8)

ax.set_xlabel(f'PC1 ({explained_var[0]*100:.1f}% variance)', fontsize=12)
ax.set_ylabel(f'PC2 ({explained_var[1]*100:.1f}% variance)', fontsize=12)
ax.set_title('Country Emission Archetypes (PCA Projection)', fontsize=14)
ax.legend(fontsize=10, loc='best')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'clustering_pca.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'clustering_pca.png'), dpi=300, bbox_inches='tight')
plt.close()

# 2. Cluster profiles radar chart
fig, axes = plt.subplots(1, final_k, figsize=(4*final_k, 5), subplot_kw=dict(polar=True))
if final_k == 1:
    axes = [axes]

radar_features = ['mean_co2_per_capita', 'mean_gdp_pc_log', 'mean_energy_pc_log', 
                   'mean_renewables_pct', 'mean_urban_pct', 'mean_industry_pct']
radar_labels = ['CO₂/cap', 'GDP/cap', 'Energy/cap', 'Renewables', 'Urban', 'Industry']

# Normalize for radar
all_vals = {f: [] for f in radar_features}
for c in range(final_k):
    for f in radar_features:
        val = cluster_profiles[str(c)].get(f, 0)
        all_vals[f].append(val if not np.isnan(val) else 0)

for idx, (c, ax) in enumerate(zip(range(final_k), axes)):
    vals = []
    for f in radar_features:
        v = cluster_profiles[str(c)].get(f, 0)
        v = v if not np.isnan(v) else 0
        all_v = all_vals[f]
        max_v = max(all_v) if max(all_v) > 0 else 1
        vals.append(v / max_v)
    
    angles = np.linspace(0, 2 * np.pi, len(radar_features), endpoint=False).tolist()
    vals += vals[:1]
    angles += angles[:1]
    
    ax.fill(angles, vals, alpha=0.25, color=colors_cluster[c])
    ax.plot(angles, vals, 'o-', linewidth=2, color=colors_cluster[c])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_labels, fontsize=8)
    archetype = cluster_profiles[str(c)].get('archetype', f'Cluster {c}')
    ax.set_title(f'{archetype}\n(n={cluster_profiles[str(c)]["n_countries"]})', fontsize=10, pad=15)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'clustering_radar.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'clustering_radar.png'), dpi=300, bbox_inches='tight')
plt.close()

# 3. Silhouette score plot
fig, ax = plt.subplots(figsize=(8, 5))
ks = sorted(silhouette_scores.keys())
sils = [silhouette_scores[k] for k in ks]
ax.plot(ks, sils, 'o-', color='steelblue', linewidth=2, markersize=8)
ax.axvline(x=final_k, color='red', linestyle='--', alpha=0.5, label=f'Selected k={final_k}')
ax.set_xlabel('Number of Clusters (k)', fontsize=12)
ax.set_ylabel('Silhouette Score', fontsize=12)
ax.set_title('Optimal Cluster Selection', fontsize=14)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'clustering_silhouette.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'clustering_silhouette.png'), dpi=300, bbox_inches='tight')
plt.close()

# === Save ===
clustering_results = {
    'n_clusters': final_k,
    'silhouette_scores': silhouette_scores,
    'best_silhouette': round(float(silhouette_scores.get(final_k, 0)), 4),
    'cluster_profiles': cluster_profiles,
    'archetype_names': archetype_naming,
    'pca_explained_variance': [round(float(v), 4) for v in explained_var],
    'n_countries_clustered': int(len(country_agg)),
}

with open(os.path.join(RESULTS_DIR, 'clustering_results.json'), 'w') as f:
    json.dump(clustering_results, f, indent=2)

# Also save country-cluster mapping
country_clusters = country_agg[['country', 'iso_code', 'cluster']].copy()
country_clusters['archetype'] = country_clusters['cluster'].astype(str).map(archetype_naming)
country_clusters.to_csv(os.path.join(RESULTS_DIR, 'country_clusters.csv'), index=False)

print(f"\nClustering results saved to {RESULTS_DIR}/clustering_results.json")
print("Done!")
