#!/usr/bin/env python3
"""
Simplified Quantization-Energy Benchmark
Uses powermetrics pipe + llama-simple sequentially
"""
import subprocess, json, time, os, re, signal
from datetime import datetime

MODEL_DIR = os.path.expanduser("~/Documents/project_carbon/models")
RESULTS_DIR = os.path.expanduser("~/Documents/project_carbon/results")
RESULTS_FILE = os.path.join(RESULTS_DIR, "quant_energy_benchmark.json")
os.makedirs(RESULTS_DIR, exist_ok=True)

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

TOKEN_LENGTHS = [128, 256, 512]
NUM_RUNS = 10
PROMPT = "Explain the concept of machine learning in detail, covering supervised learning, unsupervised learning, and reinforcement learning."

def measure_one(model_path, max_tokens):
    """Single measurement: powermetrics bg + llama-simple fg"""
    import plistlib
    
    # Start powermetrics writing to pipe
    pm = subprocess.Popen(
        ['sudo', '-n', 'powermetrics', '--samplers', 'cpu_power', '-i', '100', '-f', 'plist'],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    time.sleep(0.3)
    
    # Run inference
    t0 = time.time()
    res = subprocess.run(
        ['/opt/homebrew/bin/llama-simple', '-m', model_path, '-p', PROMPT,
         '-n', str(max_tokens), '-ngl', '99'],
        capture_output=True, text=True, timeout=300
    )
    elapsed = time.time() - t0
    
    time.sleep(0.2)
    
    # Kill powermetrics
    pm.send_signal(signal.SIGTERM)
    try:
        raw, _ = pm.communicate(timeout=3)
    except:
        pm.kill()
        raw, _ = pm.communicate()
    
    # Parse power
    powers = []
    for chunk in raw.split(b'<?xml')[1:]:
        try:
            d = plistlib.loads(b'<?xml' + chunk)
            p = d.get('processor', {}).get('combined_power', 0)
            if p > 0:
                powers.append(p / 1000.0)  # mW -> W
        except:
            pass
    
    # Parse speed
    tps = None
    eval_tok = None
    for line in res.stderr.split('\n'):
        if 'eval time' in line and 'runs' in line:
            m = re.search(r'(\d+) runs.*?(\d+\.?\d*) tokens per second', line)
            if m:
                eval_tok = int(m.group(1))
                tps = float(m.group(2))
    
    avg_w = sum(powers) / len(powers) if powers else 0
    peak_w = max(powers) if powers else 0
    energy_j = avg_w * elapsed
    
    return {
        'elapsed_s': round(elapsed, 3),
        'tokens_generated': eval_tok,
        'tokens_per_sec': tps,
        'power_samples': len(powers),
        'avg_power_w': round(avg_w, 2),
        'peak_power_w': round(peak_w, 2),
        'total_energy_j': round(energy_j, 2),
        'returncode': res.returncode,
    }

def main():
    # Load existing results if resuming
    results = []
    done_keys = set()
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            results = json.load(f)
        for r in results:
            done_keys.add(f"{r['model']}_{r['quantization']}_{r['max_tokens']}_{r['run_number']}")
    
    total = sum(len(qs) for qs in MODELS.values()) * len(TOKEN_LENGTHS) * NUM_RUNS
    done = len(results)
    
    print(f"{'='*60}")
    print(f"Quantization-Energy Benchmark (M4 Pro)")
    print(f"Total: {total} | Done: {done} | Remaining: {total - done}")
    print(f"Started: {datetime.now():%H:%M:%S}")
    print(f"{'='*60}")
    
    for model_name, quants in MODELS.items():
        for quant_name, gguf_file in quants:
            model_path = os.path.join(MODEL_DIR, gguf_file)
            if not os.path.exists(model_path):
                print(f"SKIP: {gguf_file} not found")
                continue
            
            size_gb = round(os.path.getsize(model_path) / (1024**3), 2)
            
            for max_tokens in TOKEN_LENGTHS:
                for run in range(1, NUM_RUNS + 1):
                    key = f"{model_name}_{quant_name}_{max_tokens}_{run}"
                    if key in done_keys:
                        continue
                    
                    done += 1
                    print(f"[{done}/{total}] {model_name} {quant_name} n={max_tokens} run={run}", end=" ", flush=True)
                    
                    try:
                        m = measure_one(model_path, max_tokens)
                        record = {
                            'model': model_name,
                            'quantization': quant_name,
                            'model_size_gb': size_gb,
                            'max_tokens': max_tokens,
                            'run_number': run,
                            'platform': 'Apple M4 Pro',
                            **m
                        }
                        results.append(record)
                        print(f"| {m['total_energy_j']:.1f}J {m['avg_power_w']:.1f}W {m.get('tokens_per_sec','?')}tok/s")
                        
                        # Save every run
                        with open(RESULTS_FILE, 'w') as f:
                            json.dump(results, f, indent=2)
                    except Exception as e:
                        print(f"| ERROR: {e}")
                    
                    time.sleep(1)  # cooldown
                time.sleep(2)  # between configs
    
    print(f"\n{'='*60}")
    print(f"DONE: {len(results)} runs @ {datetime.now():%H:%M:%S}")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
