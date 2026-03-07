#!/usr/bin/env python3
"""
MLX Energy + Speed Benchmark
"""
import subprocess, json, time, os, re, signal
import numpy as np
from datetime import datetime

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

RESULTS_DIR = os.path.expanduser("~/Documents/project_carbon/results")
ENERGY_FILE = os.path.join(RESULTS_DIR, "mlx_benchmark.json")

MLX_MODELS = [
    ('mlx-community/Phi-3-mini-4k-instruct-4bit', 'Phi-3-3.8B', '4bit'),
    ('mlx-community/Phi-3-mini-4k-instruct-8bit', 'Phi-3-3.8B', '8bit'),
    ('mlx-community/Llama-3.2-3B-Instruct-4bit', 'Llama-3.2-3B', '4bit'),
    ('mlx-community/Llama-3.2-3B-Instruct-8bit', 'Llama-3.2-3B', '8bit'),
    ('mlx-community/Mistral-7B-Instruct-v0.3-4bit', 'Mistral-7B', '4bit'),
    ('mlx-community/Mistral-7B-Instruct-v0.3-8bit', 'Mistral-7B', '8bit'),
]

NUM_RUNS = 5
PROMPT = "Write a detailed essay about the history and future of artificial intelligence, covering its origins in the 1950s, the development of neural networks, the deep learning revolution, and potential future breakthroughs in general intelligence."

def parse_power_from_file(filepath):
    raw = subprocess.run(['sudo', '-n', 'cat', filepath], capture_output=True).stdout
    powers_mw = [float(m) for m in re.findall(rb'<key>combined_power</key>\s*<real>([\d.]+)</real>', raw)]
    return [p / 1000.0 for p in powers_mw]

def measure_mlx_run(model_id, max_tokens=512):
    tmpfile = f'/tmp/pm_mlx_{os.getpid()}.plist'
    subprocess.run(['sudo', '-n', 'rm', '-f', tmpfile], capture_output=True)
    
    pm = subprocess.Popen(
        ['sudo', '-n', 'powermetrics', '--samplers', 'cpu_power', '-i', '100',
         '-n', '300', '-f', 'plist', '-o', tmpfile],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    time.sleep(0.5)
    
    t0 = time.time()
    res = subprocess.run(
        ['/opt/homebrew/bin/python3', '-c', f"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
from mlx_lm import load, generate
model, tokenizer = load("{model_id}")
response = generate(model, tokenizer, prompt="{PROMPT}", max_tokens={max_tokens}, verbose=True)
"""],
        capture_output=True, text=True, timeout=300,
        env={**os.environ, 'KMP_DUPLICATE_LIB_OK': 'TRUE'}
    )
    elapsed = time.time() - t0
    
    time.sleep(0.3)
    pm.send_signal(signal.SIGTERM)
    try:
        pm.wait(timeout=3)
    except:
        pm.kill()
        pm.wait()
    
    # Parse MLX verbose output for speed
    gen_tps = None
    prompt_tps = None
    tokens_generated = None
    
    output = res.stdout + res.stderr
    # MLX format: "Prompt: X tokens, Y tokens-per-sec" and "Generation: X tokens, Y tokens-per-sec"
    for line in output.split('\n'):
        m = re.search(r'Prompt:\s*(\d+)\s*tokens.*?(\d+\.?\d*)\s*tokens-per-sec', line)
        if m:
            prompt_tps = float(m.group(2))
        m = re.search(r'Generation:\s*(\d+)\s*tokens.*?(\d+\.?\d*)\s*tokens-per-sec', line)
        if m:
            tokens_generated = int(m.group(1))
            gen_tps = float(m.group(2))
    
    # Parse power
    powers = parse_power_from_file(tmpfile)
    subprocess.run(['sudo', '-n', 'rm', '-f', tmpfile], capture_output=True)
    
    if len(powers) >= 4:
        active = powers[2:-1]
        avg_w = np.mean(active)
        peak_w = max(active)
        energy_j = sum((active[i]+active[i+1])/2*0.1 for i in range(len(active)-1))
        mj_per_tok = (energy_j / tokens_generated * 1000) if tokens_generated and tokens_generated > 0 else None
    else:
        avg_w = peak_w = energy_j = mj_per_tok = None
    
    return {
        'gen_tok_s': round(gen_tps, 2) if gen_tps else None,
        'prompt_tok_s': round(prompt_tps, 2) if prompt_tps else None,
        'tokens_generated': tokens_generated,
        'elapsed_s': round(elapsed, 2),
        'power_samples': len(powers),
        'avg_power_w': round(avg_w, 2) if avg_w is not None else None,
        'peak_power_w': round(peak_w, 2) if peak_w is not None else None,
        'energy_j': round(energy_j, 2) if energy_j is not None else None,
        'mj_per_token': round(mj_per_tok, 2) if mj_per_tok is not None else None,
    }

def main():
    results = []
    done_keys = set()
    if os.path.exists(ENERGY_FILE):
        with open(ENERGY_FILE) as f:
            results = json.load(f)
        done_keys = {r['_key'] for r in results}
    
    print(f"{'='*60}")
    print(f"MLX Energy + Speed Benchmark")
    print(f"Models: {len(MLX_MODELS)} × {NUM_RUNS} runs")
    print(f"Started: {datetime.now():%H:%M:%S}")
    print(f"{'='*60}")
    
    for i, (model_id, model_name, quant) in enumerate(MLX_MODELS):
        key = f"mlx_{model_name}_{quant}"
        
        if key in done_keys:
            print(f"[{i+1}/{len(MLX_MODELS)}] {key} — done")
            continue
        
        print(f"\n[{i+1}/{len(MLX_MODELS)}] {model_id}")
        
        runs = []
        for run in range(1, NUM_RUNS + 1):
            print(f"  Run {run}/{NUM_RUNS}...", end=" ", flush=True)
            m = measure_mlx_run(model_id, max_tokens=512)
            runs.append(m)
            print(f"{m.get('avg_power_w', '?')}W | {m.get('mj_per_token', '?')} mJ/tok | {m.get('gen_tok_s', '?')} tok/s")
            time.sleep(3)
        
        valid_power = [r['avg_power_w'] for r in runs if r['avg_power_w'] is not None]
        valid_mj = [r['mj_per_token'] for r in runs if r['mj_per_token'] is not None]
        valid_tps = [r['gen_tok_s'] for r in runs if r['gen_tok_s'] is not None]
        
        record = {
            '_key': key,
            'framework': 'mlx',
            'model': model_name,
            'quantization': quant,
            'mlx_model_id': model_id,
            'platform': 'Apple M4 Pro',
            'power_median_w': round(float(np.median(valid_power)), 2) if valid_power else None,
            'power_mean_w': round(float(np.mean(valid_power)), 2) if valid_power else None,
            'mj_per_token_median': round(float(np.median(valid_mj)), 2) if valid_mj else None,
            'speed_median_tps': round(float(np.median(valid_tps)), 2) if valid_tps else None,
            'speed_mean_tps': round(float(np.mean(valid_tps)), 2) if valid_tps else None,
            'raw_runs': runs,
        }
        results.append(record)
        
        with open(ENERGY_FILE, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"  ⇒ Power: {record['power_median_w']}W | {record['mj_per_token_median']} mJ/tok | {record['speed_median_tps']} tok/s")
    
    print(f"\n{'='*60}")
    print(f"{'Model':<20} {'Quant':<6} {'Power':>7} {'mJ/tok':>8} {'tok/s':>7}")
    print('-'*50)
    for r in results:
        print(f"{r['model']:<20} {r['quantization']:<6} "
              f"{r.get('power_median_w') or 'N/A':>7} {r.get('mj_per_token_median') or 'N/A':>8} "
              f"{r.get('speed_median_tps') or 'N/A':>7}")
    print(f"\nDONE @ {datetime.now():%H:%M:%S}")

if __name__ == '__main__':
    main()
