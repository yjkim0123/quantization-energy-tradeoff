#!/usr/bin/env python3
"""
Ollama Energy + Speed + Perplexity Benchmark
Same measurement methodology as llama.cpp benchmark
"""
import subprocess, json, time, os, re, signal
import numpy as np
from datetime import datetime

RESULTS_DIR = os.path.expanduser("~/Documents/project_carbon/results")
ENERGY_FILE = os.path.join(RESULTS_DIR, "ollama_benchmark.json")
WIKI_TEST = os.path.expanduser("~/Documents/project_carbon/data/wikitext-2-raw/wiki.test.raw")

# Ollama models: model_tag -> (model_family, quantization)
OLLAMA_MODELS = [
    ('phi3:3.8b-mini-4k-instruct-q4_0', 'Phi-3-3.8B', 'Q4_0'),
    ('phi3:3.8b-mini-4k-instruct-q8_0', 'Phi-3-3.8B', 'Q8_0'),
    ('llama3.2:3b-instruct-q4_0', 'Llama-3.2-3B', 'Q4_0'),
    ('llama3.2:3b-instruct-q8_0', 'Llama-3.2-3B', 'Q8_0'),
    ('gemma2:2b-instruct-q4_0', 'Gemma-2-2B', 'Q4_0'),
    ('gemma2:2b-instruct-q8_0', 'Gemma-2-2B', 'Q8_0'),
]

NUM_RUNS = 5
PROMPT = "Write a detailed essay about the history and future of artificial intelligence, covering its origins in the 1950s, the development of neural networks, the deep learning revolution, and potential future breakthroughs in general intelligence. Include discussion of supervised learning, unsupervised learning, and reinforcement learning paradigms."

def parse_power_from_file(filepath):
    """Parse combined_power from powermetrics plist file using regex"""
    raw = subprocess.run(['sudo', '-n', 'cat', filepath], capture_output=True).stdout
    powers_mw = [float(m) for m in re.findall(rb'<key>combined_power</key>\s*<real>([\d.]+)</real>', raw)]
    return [p / 1000.0 for p in powers_mw]

def measure_ollama_run(model_tag, num_predict=512):
    """Single Ollama measurement with energy"""
    tmpfile = f'/tmp/pm_ollama_{os.getpid()}.plist'
    subprocess.run(['sudo', '-n', 'rm', '-f', tmpfile], capture_output=True)
    
    # Start powermetrics
    pm = subprocess.Popen(
        ['sudo', '-n', 'powermetrics', '--samplers', 'cpu_power', '-i', '100',
         '-n', '300', '-f', 'plist', '-o', tmpfile],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    time.sleep(0.5)
    
    # Run Ollama with /api/generate for precise control
    t0 = time.time()
    payload = json.dumps({
        "model": model_tag,
        "prompt": PROMPT,
        "stream": False,
        "options": {
            "num_predict": num_predict,
            "num_gpu": 99,
        }
    })
    
    res = subprocess.run(
        ['curl', '-s', 'http://localhost:11434/api/generate', '-d', payload],
        capture_output=True, text=True, timeout=300
    )
    elapsed = time.time() - t0
    
    # Stop powermetrics
    time.sleep(0.3)
    pm.send_signal(signal.SIGTERM)
    try:
        pm.wait(timeout=3)
    except:
        pm.kill()
        pm.wait()
    
    # Parse Ollama response
    gen_tps = None
    prompt_tps = None
    tokens_generated = None
    try:
        data = json.loads(res.stdout)
        eval_count = data.get('eval_count', 0)
        eval_duration_ns = data.get('eval_duration', 0)
        prompt_count = data.get('prompt_eval_count', 0)
        prompt_duration_ns = data.get('prompt_eval_duration', 0)
        
        tokens_generated = eval_count
        if eval_duration_ns > 0:
            gen_tps = eval_count / (eval_duration_ns / 1e9)
        if prompt_duration_ns > 0:
            prompt_tps = prompt_count / (prompt_duration_ns / 1e9)
    except:
        pass
    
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
    print(f"Ollama Energy + Speed Benchmark")
    print(f"Models: {len(OLLAMA_MODELS)} × {NUM_RUNS} runs")
    print(f"Started: {datetime.now():%H:%M:%S}")
    print(f"{'='*60}")
    
    for i, (tag, model_name, quant) in enumerate(OLLAMA_MODELS):
        key = f"ollama_{model_name}_{quant}"
        
        if key in done_keys:
            print(f"[{i+1}/{len(OLLAMA_MODELS)}] {key} — done")
            continue
        
        print(f"\n[{i+1}/{len(OLLAMA_MODELS)}] {tag}")
        
        # Warmup
        print("  Warmup...", end=" ", flush=True)
        subprocess.run(
            ['curl', '-s', 'http://localhost:11434/api/generate', '-d',
             json.dumps({"model": tag, "prompt": "Hi", "stream": False, "options": {"num_predict": 10}})],
            capture_output=True, timeout=120
        )
        print("OK")
        time.sleep(2)
        
        runs = []
        for run in range(1, NUM_RUNS + 1):
            print(f"  Run {run}/{NUM_RUNS}...", end=" ", flush=True)
            m = measure_ollama_run(tag, num_predict=512)
            runs.append(m)
            print(f"{m.get('avg_power_w', '?')}W | {m.get('mj_per_token', '?')} mJ/tok | {m.get('gen_tok_s', '?')} tok/s")
            time.sleep(3)
        
        valid_power = [r['avg_power_w'] for r in runs if r['avg_power_w'] is not None]
        valid_mj = [r['mj_per_token'] for r in runs if r['mj_per_token'] is not None]
        valid_tps = [r['gen_tok_s'] for r in runs if r['gen_tok_s'] is not None]
        
        record = {
            '_key': key,
            'framework': 'ollama',
            'model': model_name,
            'quantization': quant,
            'ollama_tag': tag,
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
    
    # Summary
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
