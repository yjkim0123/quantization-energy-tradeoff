#!/usr/bin/env python3
"""Generate publication-quality figures for the paper — v2 with review fixes"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['font.family'] = 'serif'

RESULTS = os.path.expanduser("~/Documents/project_carbon/results")
FIGDIR = os.path.expanduser("~/Documents/project_carbon/paper/figures")
os.makedirs(FIGDIR, exist_ok=True)

with open(f'{RESULTS}/full_benchmark.json') as f:
    llama_speed_ppl = json.load(f)
with open(f'{RESULTS}/energy_benchmark.json') as f:
    llama_energy = json.load(f)
with open(f'{RESULTS}/ollama_benchmark.json') as f:
    ollama = json.load(f)
with open(f'{RESULTS}/mlx_benchmark.json') as f:
    mlx = json.load(f)

# Colorblind-safe palette (Wong 2011)
COLORS = {'llama.cpp': '#D55E00', 'Ollama': '#0072B2', 'MLX': '#009E73'}
HATCHES = {'llama.cpp': '//', 'Ollama': '..', 'MLX': ''}

def get_energy_stats(results, model, quant_contains):
    """Get median and std from raw runs"""
    for r in results:
        if r['model'] == model and quant_contains in r.get('quantization', '') + r.get('quantization', ''):
            runs = r.get('raw_runs', [])
            mj_vals = [run.get('mj_per_token') for run in runs if run.get('mj_per_token') is not None]
            if mj_vals:
                return np.median(mj_vals), np.std(mj_vals), len(mj_vals)
    return None, None, 0

# ============================================================
# Fig 1: Framework comparison with error bars
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
models_plot = ['Phi-3-3.8B', 'Llama-3.2-3B', 'Mistral-7B']

for ax, model in zip(axes, models_plot):
    fw_data = {}
    # llama.cpp
    med, std, n = get_energy_stats(llama_energy, model, 'Q4')
    if med: fw_data['llama.cpp'] = (med, std)
    # Ollama
    med, std, n = get_energy_stats(ollama, model, 'Q4')
    if med: fw_data['Ollama'] = (med, std)
    # MLX
    med, std, n = get_energy_stats(mlx, model, '4bit')
    if med: fw_data['MLX'] = (med, std)
    
    frameworks = list(fw_data.keys())
    medians = [fw_data[f][0] for f in frameworks]
    stds = [fw_data[f][1] for f in frameworks]
    colors = [COLORS[f] for f in frameworks]
    hatches = [HATCHES[f] for f in frameworks]
    
    bars = ax.bar(frameworks, medians, yerr=stds, color=colors, edgecolor='black', 
                  linewidth=0.5, capsize=5, error_kw={'linewidth': 1.5})
    for bar, h in zip(bars, hatches):
        bar.set_hatch(h)
    
    ax.set_title(model, fontweight='bold', fontsize=13)
    if ax == axes[0]:
        ax.set_ylabel('Energy (mJ/token)', fontsize=12)
    
    for bar, val in zip(bars, medians):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 8,
                f'{val:.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    if model == 'Mistral-7B' and len(frameworks) < 3:
        ax.text(0.5, 0.5, 'Ollama: N/A', transform=ax.transAxes, ha='center',
                fontsize=10, fontstyle='italic', color='gray')

axes[0].set_ylim(0, 380)
fig.suptitle('Energy per Token by Framework (4-bit Quantization, n=5)', fontweight='bold', y=1.02, fontsize=14)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig1_framework_comparison.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGDIR}/fig1_framework_comparison.png', bbox_inches='tight', dpi=300)
print("Fig 1 done")

# ============================================================
# Fig 2: Power draw boxplot
# ============================================================
fig, ax = plt.subplots(figsize=(7, 5))

fw_powers = {'llama.cpp': [], 'Ollama': [], 'MLX': []}
for r in llama_energy:
    if r.get('power_median_w') and r['power_median_w'] > 1:
        fw_powers['llama.cpp'].append(r['power_median_w'])
for r in ollama:
    if r.get('power_median_w'):
        fw_powers['Ollama'].append(r['power_median_w'])
for r in mlx:
    if r.get('power_median_w'):
        fw_powers['MLX'].append(r['power_median_w'])

bp = ax.boxplot([fw_powers[f] for f in ['llama.cpp', 'Ollama', 'MLX']], 
                positions=[1, 2, 3], widths=0.5, patch_artist=True,
                medianprops=dict(color='black', linewidth=2))

for patch, fw in zip(bp['boxes'], ['llama.cpp', 'Ollama', 'MLX']):
    patch.set_facecolor(COLORS[fw])
    patch.set_alpha(0.7)

# Add individual points
for pos, fw in zip([1, 2, 3], ['llama.cpp', 'Ollama', 'MLX']):
    y = fw_powers[fw]
    x = np.random.normal(pos, 0.05, size=len(y))
    ax.scatter(x, y, c=COLORS[fw], alpha=0.5, s=30, zorder=3, edgecolors='black', linewidth=0.3)

ax.set_xticklabels(['llama.cpp\n(n=17)', 'Ollama\n(n=6)', 'MLX\n(n=6)'])
ax.set_ylabel('Power Draw (W)', fontsize=12)
ax.set_title('Power Draw Distribution by Framework', fontweight='bold', fontsize=13)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig2_power_by_framework.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGDIR}/fig2_power_by_framework.png', bbox_inches='tight', dpi=300)
print("Fig 2 done")

# ============================================================
# Fig 3: Speed vs Quantization (V-shape) — llama.cpp
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))

quant_order = ['Q2_K', 'Q3_K_M', 'Q4_K_M', 'Q5_K_M', 'Q6_K', 'Q8_0']
quant_labels = ['Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q8']
model_colors = {'Phi-3-3.8B': '#D55E00', 'Mistral-7B': '#0072B2', 'Llama-3.2-3B': '#009E73'}
model_markers = {'Phi-3-3.8B': 'o', 'Mistral-7B': 's', 'Llama-3.2-3B': '^'}

for model in ['Phi-3-3.8B', 'Mistral-7B', 'Llama-3.2-3B']:
    speeds = []
    xs = []
    for i, q in enumerate(quant_order):
        match = next((r for r in llama_speed_ppl if r['model'] == model and r['quantization'] == q), None)
        if match is None and model == 'Llama-3.2-3B':
            alt = {'Q2_K': 'IQ3_M', 'Q3_K_M': 'Q3_K_L'}.get(q)
            if alt:
                match = next((r for r in llama_speed_ppl if r['model'] == model and r['quantization'] == alt), None)
        if match and match.get('gen_tok_s') and match['gen_tok_s'] > 0:
            speeds.append(match['gen_tok_s'])
            xs.append(i)
    
    ax.plot(xs, speeds, f'-{model_markers[model]}', color=model_colors[model], 
            label=model, linewidth=2, markersize=9)

# Highlight Q4 sweet spot
ax.axvspan(1.7, 2.3, alpha=0.1, color='green')
ax.text(2, 90, 'Q4\nSweet\nSpot', ha='center', fontsize=9, color='green', fontstyle='italic')

ax.set_xticks(range(len(quant_labels)))
ax.set_xticklabels(quant_labels)
ax.set_xlabel('Quantization Level', fontsize=12)
ax.set_ylabel('Generation Speed (tokens/s)', fontsize=12)
ax.set_title('Non-Monotonic Speed vs. Quantization (llama.cpp)', fontweight='bold', fontsize=13)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig3_speed_vs_quant.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGDIR}/fig3_speed_vs_quant.png', bbox_inches='tight', dpi=300)
print("Fig 3 done")

# ============================================================
# Fig 4: Perplexity vs Quantization
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))

for model in ['Phi-3-3.8B', 'Mistral-7B', 'Llama-3.2-3B']:
    ppls = []
    xs = []
    for i, q in enumerate(quant_order):
        match = next((r for r in llama_speed_ppl if r['model'] == model and r['quantization'] == q), None)
        if match is None and model == 'Llama-3.2-3B':
            alt = {'Q2_K': 'IQ3_M', 'Q3_K_M': 'Q3_K_L'}.get(q)
            if alt:
                match = next((r for r in llama_speed_ppl if r['model'] == model and r['quantization'] == alt), None)
        if match and match.get('perplexity'):
            ppls.append(match['perplexity'])
            xs.append(i)
    
    ax.plot(xs, ppls, f'-{model_markers[model]}', color=model_colors[model],
            label=model, linewidth=2, markersize=9)

# Quality cliff annotation
ax.annotate('Quality Cliff\n(PPL +35%)', xy=(0.1, 9.09), xytext=(1.2, 10.5),
            arrowprops=dict(arrowstyle='->', color='#D55E00', lw=1.5),
            fontsize=10, color='#D55E00', fontweight='bold')

ax.axhspan(6, 7, alpha=0.05, color='green')
ax.text(4.5, 6.3, 'Acceptable\nQuality Zone', fontsize=9, color='green', fontstyle='italic', ha='center')

ax.set_xticks(range(len(quant_labels)))
ax.set_xticklabels(quant_labels)
ax.set_xlabel('Quantization Level', fontsize=12)
ax.set_ylabel('Perplexity (WikiText-2, lower is better)', fontsize=12)
ax.set_title('Perplexity vs. Quantization Level', fontweight='bold', fontsize=13)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig4_perplexity.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGDIR}/fig4_perplexity.png', bbox_inches='tight', dpi=300)
print("Fig 4 done")

# ============================================================
# Fig 5: Speed-Energy scatter with labels
# ============================================================
fig, ax = plt.subplots(figsize=(9, 6))

# llama.cpp
for r_sp in llama_speed_ppl:
    r_en = next((e for e in llama_energy if e['model']==r_sp['model'] and e['quantization']==r_sp['quantization']), None)
    if r_sp.get('gen_tok_s') and r_en and r_en.get('mj_per_token_median') and r_en['mj_per_token_median'] > 1:
        ax.scatter(r_sp['gen_tok_s'], r_en['mj_per_token_median'],
                  c=COLORS['llama.cpp'], marker='o', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)

for r in ollama:
    if r.get('speed_median_tps') and r.get('mj_per_token_median'):
        ax.scatter(r['speed_median_tps'], r['mj_per_token_median'],
                  c=COLORS['Ollama'], marker='s', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)

for r in mlx:
    if r.get('speed_median_tps') and r.get('mj_per_token_median'):
        ax.scatter(r['speed_median_tps'], r['mj_per_token_median'],
                  c=COLORS['MLX'], marker='^', s=80, alpha=0.7, edgecolors='black', linewidth=0.5)
        # Label MLX points
        label = f"{r['model'].split('-')[0]}-{r['quantization']}"
        ax.annotate(label, (r['speed_median_tps'], r['mj_per_token_median']),
                   textcoords="offset points", xytext=(5, 5), fontsize=7)

from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['llama.cpp'], markersize=10, label='llama.cpp (17 configs)'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor=COLORS['Ollama'], markersize=10, label='Ollama (6 configs)'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor=COLORS['MLX'], markersize=10, label='MLX (6 configs)'),
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

ax.set_xlabel('Generation Speed (tokens/s)', fontsize=12)
ax.set_ylabel('Energy per Token (mJ/token)', fontsize=12)
ax.set_title('Speed–Energy Landscape Across Frameworks', fontweight='bold', fontsize=13)
ax.grid(alpha=0.3)

# Pareto shading
ax.fill_between([80, 125], [0, 0], [100, 100], alpha=0.05, color='green')
ax.text(100, 15, 'Pareto\nFrontier', fontsize=9, color='green', ha='center', fontstyle='italic')

plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig5_pareto.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGDIR}/fig5_pareto.png', bbox_inches='tight', dpi=300)
print("Fig 5 done")

# ============================================================
# Fig 6: Heatmap with viridis colormap (colorblind-safe)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 4.5))

labels_x = ['Phi-3-3.8B', 'Llama-3.2-3B', 'Mistral-7B']
labels_y = ['MLX 4-bit', 'MLX 8-bit', 'Ollama Q4', 'Ollama Q8', 'llama.cpp Q4', 'llama.cpp Q8']

matrix = np.full((6, 3), np.nan)
for j, model in enumerate(['Phi-3-3.8B', 'Llama-3.2-3B', 'Mistral-7B']):
    r = next((x for x in mlx if x['model']==model and x['quantization']=='4bit'), None)
    if r and r.get('mj_per_token_median'): matrix[0, j] = r['mj_per_token_median']
    r = next((x for x in mlx if x['model']==model and x['quantization']=='8bit'), None)
    if r and r.get('mj_per_token_median'): matrix[1, j] = r['mj_per_token_median']
    r = next((x for x in ollama if x['model']==model and 'Q4' in x['quantization']), None)
    if r and r.get('mj_per_token_median'): matrix[2, j] = r['mj_per_token_median']
    r = next((x for x in ollama if x['model']==model and 'Q8' in x['quantization']), None)
    if r and r.get('mj_per_token_median'): matrix[3, j] = r['mj_per_token_median']
    r = next((x for x in llama_energy if x['model']==model and 'Q4' in x['quantization']), None)
    if r and r.get('mj_per_token_median'): matrix[4, j] = r['mj_per_token_median']
    r = next((x for x in llama_energy if x['model']==model and 'Q8' in x['quantization']), None)
    if r and r.get('mj_per_token_median') and r['mj_per_token_median'] > 1: matrix[5, j] = r['mj_per_token_median']

# Use viridis_r (colorblind-safe)
masked = np.ma.masked_invalid(matrix)
im = ax.imshow(masked, cmap='viridis_r', aspect='auto', vmin=80, vmax=350)

ax.set_xticks(range(3))
ax.set_xticklabels(labels_x, fontsize=11)
ax.set_yticks(range(6))
ax.set_yticklabels(labels_y, fontsize=10)

# Add horizontal lines between frameworks
ax.axhline(y=1.5, color='white', linewidth=2)
ax.axhline(y=3.5, color='white', linewidth=2)

for i in range(6):
    for j in range(3):
        val = matrix[i, j]
        if not np.isnan(val):
            color = 'white' if val > 200 else 'black'
            ax.text(j, i, f'{val:.0f}', ha='center', va='center', fontsize=11, fontweight='bold', color=color)
        else:
            ax.text(j, i, 'N/A', ha='center', va='center', fontsize=9, color='gray', fontstyle='italic')

plt.colorbar(im, label='mJ/token (lower is better)')
ax.set_title('Energy Efficiency: Framework × Quantization × Model', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig6_heatmap.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGDIR}/fig6_heatmap.png', bbox_inches='tight', dpi=300)
print("Fig 6 done")

print("\nAll figures saved!")
