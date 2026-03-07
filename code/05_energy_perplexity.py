#!/usr/bin/env python3
"""
Combined Energy + Perplexity Benchmark
- Longer runs for stable energy measurement
- Perplexity on wikitext-2 for quality
- 3 models × 6 quant levels
"""
import subprocess, json, time, os, re, signal, plistlib
import numpy as np
from datetime import datetime

MODEL_DIR = os.path.expanduser("~/Documents/project_carbon/models")
RESULTS_DIR = os.path.expanduser("~/Documents/project_carbon/results")
WIKI_TEST = os.path.expanduser("~/Documents/project_carbon/data/wikitext-2-raw/wiki.test.raw")
RESULTS_FILE = os.path.join(RESULTS_DIR, "energy_perplexity.json")

MODELS = {
    'Phi-3-3.8B': [
        ('Q2_K', 'Phi-3-mini-4k-instruct-Q2_K.gguf'),
        ('Q3_K_M', 'Phi-3-mini-4k-instruct-Q3_K_M.gguf'),
        ('Q4_K_M', 'Phi-3-mini-4k-instruct-Q4_K_M.gguf'),
        ('Q5_K_M', 'Phi-3-mini-4k-instruct-Q5_K_M.gguf'),
        ('Q6_K', 'Phi-3-mini-4k-instruct-Q6_K.gguf'),
        ('Q8_0', 'Phi-3-mini-4k-instruct-Q8_0.gguf'),
    ],
    'Mistral-7B': [
        ('Q2_K', 'Mistral-7B-Instruct-v0.3-Q2_K.gguf'),
        ('Q3_K_M', 'Mistral-7B-Instruct-v0.3-Q3_K_M.gguf'),
        ('Q4_K_M', 'Mistral-7B-Instruct-v0.3-Q4_K_M.gguf'),
        ('Q5_K_M', 'Mistral-7B-Instruct-v0.3-Q5_K_M.gguf'),
        ('Q6_K', 'Mistral-7B-Instruct-v0.3-Q6_K.gguf'),
        ('Q8_0', 'Mistral-7B-Instruct-v0.3-Q8_0.gguf'),
    ],
    'Llama-3.2-3B': [
        ('IQ3_M', 'Llama-3.2-3B-Instruct-IQ3_M.gguf'),
        ('Q3_K_L', 'Llama-3.2-3B-Instruct-Q3_K_L.gguf'),
        ('Q4_K_M', 'Llama-3.2-3B-Instruct-Q4_K_M.gguf'),
        ('Q5_K_M', 'Llama-3.2-3B-Instruct-Q5_K_M.gguf'),
        ('Q6_K', 'Llama-3.2-3B-Instruct-Q6_K.gguf'),
        ('Q8_0', 'Llama-3.2-3B-Instruct-Q8_0.gguf'),
    ],
}

# Longer generation for stable energy
ENERGY_TOKENS = 1024  # Generate 1024 tokens for better energy measurement
ENERGY_RUNS = 5
PROMPT = "Write a detailed essay about the history and future of artificial intelligence, covering its origins in the 1950s, the development of neural networks, the deep learning revolution, and potential future breakthroughs in general intelligence."

def measure_energy(model_path, max_tokens, run_num):
    """Measure energy with powermetrics during inference"""
    # Start powermetrics
    pm = subprocess.Popen(
        ['sudo', '-n', 'powermetrics', '--samplers', 'cpu_power', '-i', '100', '-f', 'plist'],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    time.sleep(0.5)  # stabilize
    
    # Run inference
    t0 = time.time()
    res = subprocess.run(
        ['/opt/homebrew/bin/llama-simple', '-m', model_path, '-p', PROMPT,
         '-n', str(max_tokens), '-ngl', '99'],
        capture_output=True, text=True, timeout=600
    )
    elapsed = time.time() - t0
    
    time.sleep(0.3)
    
    # Kill powermetrics
    pm.send_signal(signal.SIGTERM)
    try:
        raw, _ = pm.communicate(timeout=3)
    except:
        pm.kill()
        raw, _ = pm.communicate()
    
    # Parse power samples
    powers = []
    for chunk in raw.split(b'<?xml')[1:]:
        try:
            d = plistlib.loads(b'<?xml' + chunk)
            p = d.get('processor', {}).get('combined_power', 0)
            if p > 0:
                powers.append(p / 1000.0)
        except:
            pass
    
    # Parse speed
    tps = None
    for line in res.stderr.split('\n'):
        if 'eval time' in line and 'runs' in line:
            m = re.search(r'(\d+\.?\d*) tokens per second', line)
            if m:
                tps = float(m.group(1))
    
    # Use trapezoidal integration for energy
    if len(powers) >= 2:
        interval = 0.1  # 100ms
        energy_trap = sum((powers[i] + powers[i+1]) / 2 * interval for i in range(len(powers)-1))
        avg_w = np.mean(powers)
        peak_w = max(powers)
    else:
        energy_trap = 0
        avg_w = 0
        peak_w = 0
    
    return {
        'elapsed_s': round(elapsed, 3),
        'tokens_per_sec': tps,
        'power_samples': len(powers),
        'avg_power_w': round(avg_w, 2),
        'peak_power_w': round(peak_w, 2),
        'energy_trap_j': round(energy_trap, 2),
        'energy_simple_j': round(avg_w * elapsed, 2),
    }

def measure_perplexity(model_path):
    """Run perplexity on wikitext-2 test set"""
    res = subprocess.run(
        ['/opt/homebrew/bin/llama-perplexity', '-m', model_path,
         '-f', WIKI_TEST, '-ngl', '99', '--ppl-stride', '512'],
        capture_output=True, text=True, timeout=1200
    )
    
    # Parse final perplexity from output
    ppl = None
    for line in res.stderr.split('\n'):
        if 'Final estimate:' in line or 'perplexity' in line.lower():
            m = re.search(r'(\d+\.?\d+)\s*\+/-', line)
            if m:
                ppl = float(m.group(1))
            else:
                m = re.search(r'PPL\s*=?\s*(\d+\.?\d+)', line)
                if m:
                    ppl = float(m.group(1))
    
    # Also try stdout
    if ppl is None:
        for line in (res.stdout + res.stderr).split('\n'):
            m = re.search(r'Final estimate: PPL = (\d+\.?\d+)', line)
            if m:
                ppl = float(m.group(1))
            m2 = re.search(r'perplexity\s*=\s*(\d+\.?\d+)', line)
            if m2:
                ppl = float(m2.group(1))
    
    return ppl, res.stderr[-500:] if len(res.stderr) > 500 else res.stderr

def main():
    results = []
    done_keys = set()
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            results = json.load(f)
        for r in results:
            done_keys.add(r.get('_key', ''))
    
    total_models = sum(len(qs) for qs in MODELS.values())
    done_count = 0
    
    print(f"{'='*60}")
    print(f"Energy + Perplexity Benchmark")
    print(f"Models: {total_models} | Energy runs: {ENERGY_RUNS} each")
    print(f"Started: {datetime.now():%H:%M:%S}")
    print(f"{'='*60}")
    
    for model_name, quants in MODELS.items():
        for quant_name, gguf_file in quants:
            model_path = os.path.join(MODEL_DIR, gguf_file)
            if not os.path.exists(model_path):
                print(f"SKIP: {gguf_file}")
                continue
            
            size_gb = round(os.path.getsize(model_path) / (1024**3), 2)
            done_count += 1
            key = f"{model_name}_{quant_name}"
            
            if key in done_keys:
                print(f"[{done_count}/{total_models}] {key} — already done, skip")
                continue
            
            print(f"\n[{done_count}/{total_models}] {model_name} {quant_name} ({size_gb}GB)")
            
            # 1. Perplexity (once per model)
            print(f"  Measuring perplexity...", end=" ", flush=True)
            ppl, ppl_log = measure_perplexity(model_path)
            print(f"PPL = {ppl}")
            
            # 2. Energy (multiple runs with 1024 tokens)
            energy_runs = []
            for run in range(1, ENERGY_RUNS + 1):
                print(f"  Energy run {run}/{ENERGY_RUNS}...", end=" ", flush=True)
                e = measure_energy(model_path, ENERGY_TOKENS, run)
                energy_runs.append(e)
                print(f"{e['energy_trap_j']:.1f}J {e['avg_power_w']:.1f}W {e.get('tokens_per_sec','?')}tok/s")
                time.sleep(2)  # cooldown
            
            # Aggregate energy
            valid_energies = [r['energy_trap_j'] for r in energy_runs if r['energy_trap_j'] > 0]
            valid_powers = [r['avg_power_w'] for r in energy_runs if r['avg_power_w'] > 0]
            valid_tps = [r['tokens_per_sec'] for r in energy_runs if r.get('tokens_per_sec')]
            
            record = {
                '_key': key,
                'model': model_name,
                'quantization': quant_name,
                'model_size_gb': size_gb,
                'platform': 'Apple M4 Pro',
                'max_tokens': ENERGY_TOKENS,
                'perplexity': ppl,
                'energy_runs': ENERGY_RUNS,
                'energy_median_j': round(float(np.median(valid_energies)), 2) if valid_energies else None,
                'energy_mean_j': round(float(np.mean(valid_energies)), 2) if valid_energies else None,
                'energy_std_j': round(float(np.std(valid_energies)), 2) if valid_energies else None,
                'power_median_w': round(float(np.median(valid_powers)), 2) if valid_powers else None,
                'power_mean_w': round(float(np.mean(valid_powers)), 2) if valid_powers else None,
                'speed_median_tps': round(float(np.median(valid_tps)), 2) if valid_tps else None,
                'speed_mean_tps': round(float(np.mean(valid_tps)), 2) if valid_tps else None,
                'raw_runs': energy_runs,
            }
            results.append(record)
            
            # Save incrementally
            with open(RESULTS_FILE, 'w') as f:
                json.dump(results, f, indent=2)
            
            print(f"  → PPL={ppl} | Energy={record['energy_median_j']}J | Speed={record['speed_median_tps']}tok/s")
            time.sleep(3)
    
    print(f"\n{'='*60}")
    print(f"DONE @ {datetime.now():%H:%M:%S}")
    
    # Print summary table
    print(f"\n{'Model':<15} {'Quant':<8} {'Size':>5} {'PPL':>8} {'J':>8} {'W':>6} {'tok/s':>7}")
    print('-'*60)
    for r in results:
        print(f"{r['model']:<15} {r['quantization']:<8} {r['model_size_gb']:>5.1f} "
              f"{r['perplexity'] or 'N/A':>8} {r['energy_median_j'] or 0:>8.1f} "
              f"{r['power_median_w'] or 0:>6.1f} {r['speed_median_tps'] or 0:>7.1f}")

if __name__ == '__main__':
    main()
