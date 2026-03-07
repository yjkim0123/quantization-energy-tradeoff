#!/usr/bin/env python3
"""Generate publication-quality figures with CORRECTED energy values.
Fix: mJ/tok = avg_power_w / gen_tok_s × 1000 (not trapezoidal integration)
"""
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

COLORS = {'llama.cpp': '#D55E00', 'Ollama': '#0072B2', 'MLX': '#009E73'}
HATCHES = {'llama.cpp': '//', 'Ollama': '..', 'MLX': ''}

def corrected_mj(entry):
    """Compute corrected mJ/tok = P/speed for each run, return median and std"""
    runs = entry.get('raw_runs', [])
    vals = []
    for r in runs:
        p = r.get('avg_power_w')
        s = r.get('gen_tok_s')
        if p and s and s > 0:
            vals.append(p / s * 1000)
    if vals:
        return float(np.median(vals)), float(np.std(vals)), len(vals)
    return None, None, 0

def get_corrected_energy(results, model, quant_contains):
    """Get corrected median mJ/tok and std"""
    for r in results:
        m = r.get('model', '')
        q = r.get('quantization', '')
        if model in m and quant_contains in q:
            return corrected_mj(r)
    return None, None, 0

# ============================================================
# Fig 1: Framework comparison with error bars (CORRECTED)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
models_plot = ['Phi-3-3.8B', 'Llama-3.2-3B', 'Mistral-7B']

for ax, model in zip(axes, models_plot):
    fw_data = {}
    med, std, n = get_corrected_energy(llama_energy, model, 'Q4')
    if med: fw_data['llama.cpp'] = (med, std)
    med, std, n = get_corrected_energy(ollama, model, 'Q4')
    if med: fw_data['Ollama'] = (med, std)
    med, std, n = get_corrected_energy(mlx, model, '4bit')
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
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 12,
                f'{val:.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    if model == 'Mistral-7B' and len(frameworks) < 3:
        ax.text(0.5, 0.5, 'Ollama: N/A', transform=ax.transAxes, ha='center',
                fontsize=10, fontstyle='italic', color='gray')

axes[0].set_ylim(0, 650)
fig.suptitle('Energy per Token by Framework (4-bit Quantization, n=5)', fontweight='bold', y=1.02, fontsize=14)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig1_framework_comparison.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGDIR}/fig1_framework_comparison.png', bbox_inches='tight', dpi=300)
plt.close()
print("Fig 1 done")

# ============================================================
# Fig 2: Power draw boxplot (unchanged — power values are correct)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 5))

fw_powers = {'llama.cpp': [], 'Ollama': [], 'MLX': []}
for r in llama_energy:
    for run in r.get('raw_runs', []):
        p = run.get('avg_power_w')
        if p and p > 1:
            fw_powers['llama.cpp'].append(p)
for r in ollama:
    for run in r.get('raw_runs', []):
        p = run.get('avg_power_w')
        if p and p > 1:
            fw_powers['Ollama'].append(p)
for r in mlx:
    for run in r.get('raw_runs', []):
        p = run.get('avg_power_w')
        if p and p > 1:
            fw_powers['MLX'].append(p)

bp = ax.boxplot([fw_powers[f] for f in ['llama.cpp', 'Ollama', 'MLX']], 
                positions=[1, 2, 3], widths=0.5, patch_artist=True,
                medianprops=dict(color='black', linewidth=2))

for patch, fw in zip(bp['boxes'], ['llama.cpp', 'Ollama', 'MLX']):
    patch.set_facecolor(COLORS[fw])
    patch.set_alpha(0.7)

for pos, fw in zip([1, 2, 3], ['llama.cpp', 'Ollama', 'MLX']):
    y = fw_powers[fw]
    x = np.random.normal(pos, 0.05, size=len(y))
    ax.scatter(x, y, c=COLORS[fw], alpha=0.5, s=30, zorder=3, edgecolors='black', linewidth=0.3)

ax.set_xticklabels([f'llama.cpp\n(n={len(fw_powers["llama.cpp"])})', 
                     f'Ollama\n(n={len(fw_powers["Ollama"])})', 
                     f'MLX\n(n={len(fw_powers["MLX"])})'])
ax.set_ylabel('Power Draw (W)', fontsize=12)
ax.set_title('Power Draw Distribution by Framework', fontweight='bold', fontsize=13)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig2_power_by_framework.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGDIR}/fig2_power_by_framework.png', bbox_inches='tight', dpi=300)
plt.close()
print("Fig 2 done")

# ============================================================
# Fig 3: Speed vs Quantization — unchanged (speed is correct)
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
plt.close()
print("Fig 3 done")

# ============================================================
# Fig 4: Perplexity vs Quantization — unchanged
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
plt.close()
print("Fig 4 done")

# ============================================================
# Fig 5: Speed-Energy scatter (CORRECTED)
# ============================================================
fig, ax = plt.subplots(figsize=(9, 6))

# llama.cpp — corrected energy
for r_en in llama_energy:
    med, std, n = corrected_mj(r_en)
    speed = r_en.get('speed_median_tps')
    if speed and speed > 0 and med and med > 1:
        ax.scatter(speed, med, c=COLORS['llama.cpp'], marker='o', s=60, alpha=0.7,
                  edgecolors='black', linewidth=0.5)

for r in ollama:
    med, std, n = corrected_mj(r)
    speed = r.get('speed_median_tps')
    if speed and med:
        ax.scatter(speed, med, c=COLORS['Ollama'], marker='s', s=60, alpha=0.7,
                  edgecolors='black', linewidth=0.5)

for r in mlx:
    med, std, n = corrected_mj(r)
    speed = r.get('speed_median_tps')
    if speed and med:
        ax.scatter(speed, med, c=COLORS['MLX'], marker='^', s=80, alpha=0.7,
                  edgecolors='black', linewidth=0.5)
        label = f"{r['model'].split('-')[0]}-{r['quantization']}"
        ax.annotate(label, (speed, med), textcoords="offset points", xytext=(5, 5), fontsize=7)

from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['llama.cpp'], markersize=10, label='llama.cpp'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor=COLORS['Ollama'], markersize=10, label='Ollama'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor=COLORS['MLX'], markersize=10, label='MLX'),
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
ax.set_xlabel('Generation Speed (tokens/s)', fontsize=12)
ax.set_ylabel('Energy per Token (mJ/token)', fontsize=12)
ax.set_title('Speed–Energy Landscape Across Frameworks', fontweight='bold', fontsize=13)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig5_pareto.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGDIR}/fig5_pareto.png', bbox_inches='tight', dpi=300)
plt.close()
print("Fig 5 done")

# ============================================================
# Fig 6: Heatmap (CORRECTED)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 4.5))

labels_x = ['Phi-3-3.8B', 'Llama-3.2-3B', 'Mistral-7B']
labels_y = ['MLX 4-bit', 'MLX 8-bit', 'Ollama Q4', 'Ollama Q8', 'llama.cpp Q4', 'llama.cpp Q8']

matrix = np.full((6, 3), np.nan)
for j, model in enumerate(['Phi-3-3.8B', 'Llama-3.2-3B', 'Mistral-7B']):
    r = next((x for x in mlx if x['model']==model and x['quantization']=='4bit'), None)
    if r: m, _, _ = corrected_mj(r); matrix[0, j] = m if m else np.nan
    r = next((x for x in mlx if x['model']==model and x['quantization']=='8bit'), None)
    if r: m, _, _ = corrected_mj(r); matrix[1, j] = m if m else np.nan
    r = next((x for x in ollama if x['model']==model and 'Q4' in x['quantization']), None)
    if r: m, _, _ = corrected_mj(r); matrix[2, j] = m if m else np.nan
    r = next((x for x in ollama if x['model']==model and 'Q8' in x['quantization']), None)
    if r: m, _, _ = corrected_mj(r); matrix[3, j] = m if m else np.nan
    r = next((x for x in llama_energy if x['model']==model and 'Q4' in x['quantization']), None)
    if r: m, _, _ = corrected_mj(r); matrix[4, j] = m if m else np.nan
    r = next((x for x in llama_energy if x['model']==model and 'Q8' in x['quantization']), None)
    if r:
        m, _, _ = corrected_mj(r)
        if m and m > 1: matrix[5, j] = m

masked = np.ma.masked_invalid(matrix)
im = ax.imshow(masked, cmap='viridis_r', aspect='auto', vmin=80, vmax=600)

ax.set_xticks(range(3))
ax.set_xticklabels(labels_x, fontsize=11)
ax.set_yticks(range(6))
ax.set_yticklabels(labels_y, fontsize=10)
ax.axhline(y=1.5, color='white', linewidth=2)
ax.axhline(y=3.5, color='white', linewidth=2)

for i in range(6):
    for j in range(3):
        val = matrix[i, j]
        if not np.isnan(val):
            color = 'white' if val > 300 else 'black'
            ax.text(j, i, f'{val:.0f}', ha='center', va='center', fontsize=11, fontweight='bold', color=color)
        else:
            ax.text(j, i, 'N/A', ha='center', va='center', fontsize=9, color='gray', fontstyle='italic')

plt.colorbar(im, label='mJ/token (lower is better)')
ax.set_title('Energy Efficiency: Framework × Quantization × Model', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig6_heatmap.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGDIR}/fig6_heatmap.png', bbox_inches='tight', dpi=300)
plt.close()
print("Fig 6 done")

print("\n✅ All 6 figures regenerated with corrected energy values!")
