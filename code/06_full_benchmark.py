#!/usr/bin/env python3
"""
Full Benchmark: llama-bench (speed) + llama-perplexity (quality) + powermetrics (energy)
Uses llama-bench for reliable speed metrics, separate energy measurement with long runs
"""
import subprocess, json, time, os, re, signal, plistlib
import numpy as np
from datetime import datetime

MODEL_DIR = os.path.expanduser("~/Documents/project_carbon/models")
RESULTS_DIR = os.path.expanduser("~/Documents/project_carbon/results")
WIKI_TEST = os.path.expanduser("~/Documents/project_carbon/data/wikitext-2-raw/wiki.test.raw")
RESULTS_FILE = os.path.join(RESULTS_DIR, "full_benchmark.json")

MODELS = [
    ('Phi-3-3.8B', 'Q2_K', 'Phi-3-mini-4k-instruct-Q2_K.gguf'),
    ('Phi-3-3.8B', 'Q3_K_M', 'Phi-3-mini-4k-instruct-Q3_K_M.gguf'),
    ('Phi-3-3.8B', 'Q4_K_M', 'Phi-3-mini-4k-instruct-Q4_K_M.gguf'),
    ('Phi-3-3.8B', 'Q5_K_M', 'Phi-3-mini-4k-instruct-Q5_K_M.gguf'),
    ('Phi-3-3.8B', 'Q6_K', 'Phi-3-mini-4k-instruct-Q6_K.gguf'),
    ('Phi-3-3.8B', 'Q8_0', 'Phi-3-mini-4k-instruct-Q8_0.gguf'),
    ('Mistral-7B', 'Q2_K', 'Mistral-7B-Instruct-v0.3-Q2_K.gguf'),
    ('Mistral-7B', 'Q3_K_M', 'Mistral-7B-Instruct-v0.3-Q3_K_M.gguf'),
    ('Mistral-7B', 'Q4_K_M', 'Mistral-7B-Instruct-v0.3-Q4_K_M.gguf'),
    ('Mistral-7B', 'Q5_K_M', 'Mistral-7B-Instruct-v0.3-Q5_K_M.gguf'),
    ('Mistral-7B', 'Q6_K', 'Mistral-7B-Instruct-v0.3-Q6_K.gguf'),
    ('Mistral-7B', 'Q8_0', 'Mistral-7B-Instruct-v0.3-Q8_0.gguf'),
    ('Llama-3.2-3B', 'IQ3_M', 'Llama-3.2-3B-Instruct-IQ3_M.gguf'),
    ('Llama-3.2-3B', 'Q3_K_L', 'Llama-3.2-3B-Instruct-Q3_K_L.gguf'),
    ('Llama-3.2-3B', 'Q4_K_M', 'Llama-3.2-3B-Instruct-Q4_K_M.gguf'),
    ('Llama-3.2-3B', 'Q5_K_M', 'Llama-3.2-3B-Instruct-Q5_K_M.gguf'),
    ('Llama-3.2-3B', 'Q6_K', 'Llama-3.2-3B-Instruct-Q6_K.gguf'),
    ('Llama-3.2-3B', 'Q8_0', 'Llama-3.2-3B-Instruct-Q8_0.gguf'),
]

def run_bench(model_path):
    """Run llama-bench for speed metrics"""
    res = subprocess.run(
        ['/opt/homebrew/bin/llama-bench', '-m', model_path,
         '-n', '512', '-p', '512', '-r', '5', '-ngl', '99', '-o', 'json'],
        capture_output=True, text=True, timeout=600
    )
    try:
        data = json.loads(res.stdout)
        # data[0] = prompt processing, data[1] = generation
        pp_ts = data[0]['avg_ts'] if len(data) > 0 else None
        gen_ts = data[1]['avg_ts'] if len(data) > 1 else None
        gen_std = data[1]['stddev_ts'] if len(data) > 1 else None
        return {
            'prompt_tok_s': round(pp_ts, 2) if pp_ts else None,
            'gen_tok_s': round(gen_ts, 2) if gen_ts else None,
            'gen_tok_s_std': round(gen_std, 4) if gen_std else None,
            'bench_raw': data,
        }
    except:
        return {'prompt_tok_s': None, 'gen_tok_s': None, 'gen_tok_s_std': None, 'bench_raw': res.stderr[-200:]}

def run_perplexity(model_path, chunks=50):
    """Run perplexity on wikitext-2"""
    res = subprocess.run(
        ['/opt/homebrew/bin/llama-perplexity', '-m', model_path,
         '-f', WIKI_TEST, '-ngl', '99', '--chunks', str(chunks)],
        capture_output=True, text=True, timeout=600
    )
    # Parse PPL from stdout: "... [50]12.345,"
    ppl = None
    for line in res.stdout.strip().split('\n'):
        # Find last [N]value pattern
        matches = re.findall(r'\[(\d+)\]([\d.]+)', line)
        if matches:
            ppl = float(matches[-1][1])
    return ppl

def measure_energy_during_bench(model_path):
    """Run powermetrics during a llama-bench run for energy"""
    # Start powermetrics
    pm = subprocess.Popen(
        ['sudo', '-n', 'powermetrics', '--samplers', 'cpu_power', '-i', '100', '-f', 'plist'],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    time.sleep(0.5)
    
    # Run generation benchmark (512 tokens × 3 reps for longer measurement window)
    t0 = time.time()
    subprocess.run(
        ['/opt/homebrew/bin/llama-bench', '-m', model_path,
         '-n', '512', '-p', '0', '-r', '3', '-ngl', '99', '-o', 'json'],
        capture_output=True, text=True, timeout=600
    )
    elapsed = time.time() - t0
    
    time.sleep(0.3)
    pm.send_signal(signal.SIGTERM)
    try:
        raw, _ = pm.communicate(timeout=3)
    except:
        pm.kill()
        raw, _ = pm.communicate()
    
    powers = []
    for chunk in raw.split(b'<?xml')[1:]:
        try:
            d = plistlib.loads(b'<?xml' + chunk)
            p = d.get('processor', {}).get('combined_power', 0)
            if p > 0:
                powers.append(p / 1000.0)
        except:
            pass
    
    if len(powers) >= 2:
        energy = sum((powers[i]+powers[i+1])/2*0.1 for i in range(len(powers)-1))
        return {
            'energy_j': round(energy, 2),
            'avg_power_w': round(np.mean(powers), 2),
            'peak_power_w': round(float(np.max(powers)), 2),
            'power_samples': len(powers),
            'elapsed_s': round(elapsed, 2),
            'energy_per_token_mj': round((energy / (512*3)) * 1000, 2) if energy > 0 else None,
        }
    return {'energy_j': None, 'avg_power_w': None, 'power_samples': len(powers), 'elapsed_s': round(elapsed, 2)}

def main():
    results = []
    done_keys = set()
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            results = json.load(f)
        done_keys = {r['_key'] for r in results}
    
    print(f"{'='*60}")
    print(f"Full Benchmark: Speed + Perplexity + Energy")
    print(f"Models: {len(MODELS)} | Started: {datetime.now():%H:%M:%S}")
    print(f"{'='*60}")
    
    for i, (model_name, quant_name, gguf_file) in enumerate(MODELS):
        model_path = os.path.join(MODEL_DIR, gguf_file)
        key = f"{model_name}_{quant_name}"
        
        if not os.path.exists(model_path):
            print(f"SKIP: {gguf_file}")
            continue
        if key in done_keys:
            print(f"[{i+1}/{len(MODELS)}] {key} — done, skip")
            continue
        
        size_gb = round(os.path.getsize(model_path) / (1024**3), 2)
        print(f"\n[{i+1}/{len(MODELS)}] {model_name} {quant_name} ({size_gb}GB)")
        
        # 1. Speed (llama-bench)
        print(f"  Speed...", end=" ", flush=True)
        bench = run_bench(model_path)
        print(f"gen={bench['gen_tok_s']} tok/s")
        
        # 2. Perplexity
        print(f"  Perplexity...", end=" ", flush=True)
        ppl = run_perplexity(model_path, chunks=50)
        print(f"PPL={ppl}")
        
        # 3. Energy
        print(f"  Energy...", end=" ", flush=True)
        energy = measure_energy_during_bench(model_path)
        print(f"{energy.get('avg_power_w', '?')}W, {energy.get('energy_per_token_mj', '?')} mJ/tok")
        
        record = {
            '_key': key,
            'model': model_name,
            'quantization': quant_name,
            'model_size_gb': size_gb,
            'platform': 'Apple M4 Pro',
            'gen_tok_s': bench['gen_tok_s'],
            'gen_tok_s_std': bench['gen_tok_s_std'],
            'prompt_tok_s': bench['prompt_tok_s'],
            'perplexity': ppl,
            **{k: v for k, v in energy.items() if k != 'elapsed_s'},
        }
        results.append(record)
        
        with open(RESULTS_FILE, 'w') as f:
            json.dump(results, f, indent=2)
        
        time.sleep(3)
    
    # Summary
    print(f"\n{'='*70}")
    print(f"{'Model':<15} {'Quant':<8} {'GB':>4} {'PPL':>8} {'tok/s':>7} {'W':>6} {'mJ/tok':>8}")
    print('-'*60)
    for r in sorted(results, key=lambda x: (x['model'], x.get('model_size_gb', 0))):
        print(f"{r['model']:<15} {r['quantization']:<8} {r['model_size_gb']:>4.1f} "
              f"{r.get('perplexity') or 'N/A':>8} {r.get('gen_tok_s') or 0:>7.1f} "
              f"{r.get('avg_power_w') or 0:>6.1f} {r.get('energy_per_token_mj') or 'N/A':>8}")
    
    print(f"\nDONE @ {datetime.now():%H:%M:%S}")

if __name__ == '__main__':
    main()
