#!/usr/bin/env python3
"""
Energy-only benchmark using powermetrics with file output + regex parsing
Measures power during llama-bench generation runs
"""
import subprocess, json, time, os, re, signal
import numpy as np
from datetime import datetime

MODEL_DIR = os.path.expanduser("~/Documents/project_carbon/models")
RESULTS_DIR = os.path.expanduser("~/Documents/project_carbon/results")
ENERGY_FILE = os.path.join(RESULTS_DIR, "energy_benchmark.json")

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

NUM_ENERGY_RUNS = 5

def parse_power_from_file(filepath):
    """Parse combined_power from powermetrics plist file using regex"""
    raw = subprocess.run(['sudo', '-n', 'cat', filepath], capture_output=True).stdout
    # Find all combined_power values
    powers_mw = [float(m) for m in re.findall(rb'<key>combined_power</key>\s*<real>([\d.]+)</real>', raw)]
    # Also get individual components
    cpu_powers = [float(m) for m in re.findall(rb'<key>cpu_power</key>\s*<real>([\d.]+)</real>', raw)]
    gpu_powers = [float(m) for m in re.findall(rb'<key>gpu_power</key>\s*<real>([\d.]+)</real>', raw)]
    ane_powers = [float(m) for m in re.findall(rb'<key>ane_power</key>\s*<real>([\d.]+)</real>', raw)]
    
    # Convert mW to W
    powers_w = [p / 1000.0 for p in powers_mw]
    return {
        'combined_w': powers_w,
        'cpu_w': [p / 1000.0 for p in cpu_powers],
        'gpu_w': [p / 1000.0 for p in gpu_powers],
        'ane_w': [p / 1000.0 for p in ane_powers],
    }

def measure_energy(model_path, run_num):
    """Measure energy during 3-rep llama-bench generation"""
    tmpfile = f'/tmp/pm_energy_{os.getpid()}_{run_num}.plist'
    subprocess.run(['sudo', '-n', 'rm', '-f', tmpfile], capture_output=True)
    
    # Start powermetrics (200 samples = 20 sec, enough for any model)
    pm = subprocess.Popen(
        ['sudo', '-n', 'powermetrics', '--samplers', 'cpu_power', '-i', '100', '-n', '200', '-f', 'plist', '-o', tmpfile],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    time.sleep(0.5)
    
    # Run generation benchmark: 512 tokens × 3 reps
    t0 = time.time()
    res = subprocess.run(
        ['/opt/homebrew/bin/llama-bench', '-m', model_path,
         '-n', '512', '-p', '0', '-r', '3', '-ngl', '99', '-o', 'json'],
        capture_output=True, text=True, timeout=300
    )
    elapsed = time.time() - t0
    
    # Wait a moment, then kill powermetrics
    time.sleep(0.3)
    pm.send_signal(signal.SIGTERM)
    try:
        pm.wait(timeout=3)
    except:
        pm.kill()
        pm.wait()
    
    # Parse speed
    gen_ts = None
    try:
        bench = json.loads(res.stdout)
        gen_ts = bench[0]['avg_ts'] if bench else None
    except:
        pass
    
    # Parse power
    power_data = parse_power_from_file(tmpfile)
    subprocess.run(['sudo', '-n', 'rm', '-f', tmpfile], capture_output=True)
    
    combined = power_data['combined_w']
    if len(combined) >= 3:
        # Skip first 2 samples (warmup) and last 1 (cooldown)
        active = combined[2:-1] if len(combined) > 4 else combined
        avg_w = np.mean(active)
        std_w = np.std(active)
        peak_w = max(active)
        # Trapezoidal energy for active period
        energy_j = sum((active[i]+active[i+1])/2*0.1 for i in range(len(active)-1))
        tokens_total = 512 * 3  # 3 reps
        mj_per_tok = (energy_j / tokens_total) * 1000 if tokens_total > 0 else None
    else:
        avg_w = std_w = peak_w = energy_j = mj_per_tok = None
    
    return {
        'gen_tok_s': round(gen_ts, 2) if gen_ts else None,
        'elapsed_s': round(elapsed, 2),
        'power_samples': len(combined),
        'avg_power_w': round(avg_w, 2) if avg_w else None,
        'std_power_w': round(std_w, 2) if std_w else None,
        'peak_power_w': round(peak_w, 2) if peak_w else None,
        'energy_j': round(energy_j, 2) if energy_j else None,
        'mj_per_token': round(mj_per_tok, 2) if mj_per_tok else None,
        'gpu_avg_w': round(np.mean(power_data['gpu_w'][2:-1]), 2) if len(power_data['gpu_w']) > 4 else None,
        'cpu_avg_w': round(np.mean(power_data['cpu_w'][2:-1]), 2) if len(power_data['cpu_w']) > 4 else None,
    }

def main():
    results = []
    done_keys = set()
    if os.path.exists(ENERGY_FILE):
        with open(ENERGY_FILE) as f:
            results = json.load(f)
        done_keys = {r['_key'] for r in results}
    
    print(f"{'='*60}")
    print(f"Energy Benchmark (powermetrics → file → regex)")
    print(f"Models: {len(MODELS)} × {NUM_ENERGY_RUNS} runs")
    print(f"Started: {datetime.now():%H:%M:%S}")
    print(f"{'='*60}")
    
    for i, (model_name, quant_name, gguf_file) in enumerate(MODELS):
        model_path = os.path.join(MODEL_DIR, gguf_file)
        key = f"{model_name}_{quant_name}"
        
        if not os.path.exists(model_path):
            print(f"SKIP: {gguf_file}")
            continue
        if key in done_keys:
            print(f"[{i+1}/{len(MODELS)}] {key} — done")
            continue
        
        size_gb = round(os.path.getsize(model_path) / (1024**3), 2)
        print(f"\n[{i+1}/{len(MODELS)}] {model_name} {quant_name} ({size_gb}GB)")
        
        runs = []
        for run in range(1, NUM_ENERGY_RUNS + 1):
            print(f"  Run {run}/{NUM_ENERGY_RUNS}...", end=" ", flush=True)
            m = measure_energy(model_path, run)
            runs.append(m)
            print(f"{m.get('avg_power_w', '?')}W | {m.get('mj_per_token', '?')} mJ/tok | {m.get('gen_tok_s', '?')} tok/s | samples={m['power_samples']}")
            time.sleep(3)  # cooldown between runs
        
        # Aggregate
        valid_power = [r['avg_power_w'] for r in runs if r['avg_power_w'] is not None]
        valid_mj = [r['mj_per_token'] for r in runs if r['mj_per_token'] is not None]
        valid_tps = [r['gen_tok_s'] for r in runs if r['gen_tok_s'] is not None]
        
        record = {
            '_key': key,
            'model': model_name,
            'quantization': quant_name,
            'model_size_gb': size_gb,
            'platform': 'Apple M4 Pro',
            'power_median_w': round(float(np.median(valid_power)), 2) if valid_power else None,
            'power_mean_w': round(float(np.mean(valid_power)), 2) if valid_power else None,
            'power_std_w': round(float(np.std(valid_power)), 2) if valid_power else None,
            'mj_per_token_median': round(float(np.median(valid_mj)), 2) if valid_mj else None,
            'mj_per_token_mean': round(float(np.mean(valid_mj)), 2) if valid_mj else None,
            'speed_median_tps': round(float(np.median(valid_tps)), 2) if valid_tps else None,
            'gpu_avg_w': round(float(np.mean([r['gpu_avg_w'] for r in runs if r.get('gpu_avg_w')])), 2) if any(r.get('gpu_avg_w') for r in runs) else None,
            'cpu_avg_w': round(float(np.mean([r['cpu_avg_w'] for r in runs if r.get('cpu_avg_w')])), 2) if any(r.get('cpu_avg_w') for r in runs) else None,
            'raw_runs': runs,
        }
        results.append(record)
        
        with open(ENERGY_FILE, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"  ⇒ Power: {record['power_median_w']}W | {record['mj_per_token_median']} mJ/tok | {record['speed_median_tps']} tok/s")
    
    # Summary
    print(f"\n{'='*70}")
    print(f"{'Model':<15} {'Quant':<8} {'Power(W)':>8} {'mJ/tok':>8} {'tok/s':>7}")
    print('-'*50)
    for r in results:
        print(f"{r['model']:<15} {r['quantization']:<8} "
              f"{r.get('power_median_w') or 'N/A':>8} {r.get('mj_per_token_median') or 'N/A':>8} "
              f"{r.get('speed_median_tps') or 'N/A':>7}")
    
    print(f"\nDONE @ {datetime.now():%H:%M:%S}")

if __name__ == '__main__':
    main()
