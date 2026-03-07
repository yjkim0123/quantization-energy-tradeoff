#!/usr/bin/env python3
"""
Quantization-Energy Benchmark on Apple M4 Pro
Measures energy consumption per quantization level using powermetrics + llama-cli
3 models × 6 quant levels × 3 token lengths × 10 runs = 540 runs
"""
import subprocess
import json
import time
import os
import re
import signal
import sys
from datetime import datetime

MODEL_DIR = os.path.expanduser("~/Documents/project_carbon/models")
RESULTS_DIR = os.path.expanduser("~/Documents/project_carbon/results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Model configs
MODELS = {
    'Phi-3-3.8B': {
        'Q2_K': 'Phi-3-mini-4k-instruct-Q2_K.gguf',
        'Q3_K_M': 'Phi-3-mini-4k-instruct-Q3_K_M.gguf',
        'Q4_K_M': 'Phi-3-mini-4k-instruct-Q4_K_M.gguf',
        'Q5_K_M': 'Phi-3-mini-4k-instruct-Q5_K_M.gguf',
        'Q6_K': 'Phi-3-mini-4k-instruct-Q6_K.gguf',
        'Q8_0': 'Phi-3-mini-4k-instruct-Q8_0.gguf',
    },
    'Mistral-7B': {
        'Q2_K': 'Mistral-7B-Instruct-v0.3-Q2_K.gguf',
        'Q3_K_M': 'Mistral-7B-Instruct-v0.3-Q3_K_M.gguf',
        'Q4_K_M': 'Mistral-7B-Instruct-v0.3-Q4_K_M.gguf',
        'Q5_K_M': 'Mistral-7B-Instruct-v0.3-Q5_K_M.gguf',
        'Q6_K': 'Mistral-7B-Instruct-v0.3-Q6_K.gguf',
        'Q8_0': 'Mistral-7B-Instruct-v0.3-Q8_0.gguf',
    },
    'Llama-3.2-3B': {
        'IQ3_M': 'Llama-3.2-3B-Instruct-IQ3_M.gguf',
        'Q3_K_L': 'Llama-3.2-3B-Instruct-Q3_K_L.gguf',
        'Q4_K_M': 'Llama-3.2-3B-Instruct-Q4_K_M.gguf',
        'Q5_K_M': 'Llama-3.2-3B-Instruct-Q5_K_M.gguf',
        'Q6_K': 'Llama-3.2-3B-Instruct-Q6_K.gguf',
        'Q8_0': 'Llama-3.2-3B-Instruct-Q8_0.gguf',
    }
}

TOKEN_LENGTHS = [128, 256, 512]
NUM_RUNS = 10
PROMPT = "Explain the concept of machine learning in detail, covering supervised learning, unsupervised learning, and reinforcement learning."
POWERMETRICS_INTERVAL = 100  # ms

def run_powermetrics(duration_hint=60):
    """Start powermetrics in background, return process"""
    # Use temp file to capture output (avoids pipe buffering issues)
    import tempfile
    tmpfile = tempfile.NamedTemporaryFile(delete=False, suffix='.plist')
    tmpfile.close()
    cmd = ['sudo', '-n', 'powermetrics', 
           '--samplers', 'cpu_power',
           '-i', str(POWERMETRICS_INTERVAL),
           '-f', 'plist',
           '-o', tmpfile.name]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc._tmpfile = tmpfile.name
    return proc

def parse_powermetrics_output(raw_output):
    """Parse powermetrics plist output to extract power samples"""
    import plistlib
    samples = []
    # Split by XML document boundaries
    chunks = raw_output.split(b'<?xml')
    for chunk in chunks[1:]:  # skip first empty
        try:
            data = plistlib.loads(b'<?xml' + chunk)
            # Get combined power (CPU + GPU + ANE + DRAM)
            power = 0
            if 'processor' in data:
                proc = data['processor']
                power = proc.get('combined_power', 0)  # mW
                if power == 0:
                    # Try individual components
                    power = (proc.get('cpu_power', 0) + 
                            proc.get('gpu_power', 0) +
                            proc.get('ane_power', 0) +
                            proc.get('dram_power', 0))
            if power > 0:
                samples.append(power / 1000.0)  # Convert mW to W
        except:
            continue
    return samples

def run_inference(model_path, max_tokens, prompt):
    """Run llama-simple inference and return timing info"""
    cmd = [
        '/opt/homebrew/bin/llama-simple',
        '-m', model_path,
        '-p', prompt,
        '-n', str(max_tokens),
        '-ngl', '99',  # offload all layers to GPU (Metal)
    ]
    
    start = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    elapsed = time.time() - start
    
    # Parse tokens/sec from llama.cpp output (in stderr)
    tokens_per_sec = None
    eval_tokens = None
    prompt_tokens = None
    for line in result.stderr.split('\n'):
        if 'eval time' in line:
            m = re.search(r'(\d+) runs\s+\(\s*(\d+\.?\d*) ms per token,\s+(\d+\.?\d*) tokens per second\)', line)
            if m:
                eval_tokens = int(m.group(1))
                tokens_per_sec = float(m.group(3))
        if 'prompt eval time' in line:
            m = re.search(r'(\d+) tokens', line)
            if m:
                prompt_tokens = int(m.group(1))
    
    return {
        'elapsed_s': elapsed,
        'tokens_generated': eval_tokens,
        'prompt_tokens': prompt_tokens,
        'tokens_per_sec': tokens_per_sec,
        'output_length': len(result.stdout),
        'returncode': result.returncode
    }

def measure_single_run(model_path, max_tokens, prompt):
    """Measure energy for a single inference run"""
    # Start powermetrics
    pm_proc = run_powermetrics()
    time.sleep(0.5)  # Let powermetrics stabilize
    
    # Run inference
    inference_result = run_inference(model_path, max_tokens, prompt)
    
    time.sleep(0.3)  # Capture tail power
    
    # Stop powermetrics
    pm_proc.send_signal(signal.SIGINT)
    try:
        pm_proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pm_proc.kill()
        pm_proc.wait()
    
    # Read output from temp file
    tmpfile = pm_proc._tmpfile
    try:
        with open(tmpfile, 'rb') as f:
            raw_output = f.read()
        os.unlink(tmpfile)
    except:
        raw_output = b''
    
    # Parse power samples
    power_samples = parse_powermetrics_output(raw_output)
    
    if len(power_samples) > 0:
        avg_power = sum(power_samples) / len(power_samples)
        peak_power = max(power_samples)
        # Energy = avg_power × time (trapezoidal approximation)
        total_energy_j = avg_power * inference_result['elapsed_s']
        # More precise: sum of intervals
        interval_s = POWERMETRICS_INTERVAL / 1000.0
        energy_precise = sum(p * interval_s for p in power_samples)
    else:
        avg_power = 0
        peak_power = 0
        total_energy_j = 0
        energy_precise = 0
    
    return {
        **inference_result,
        'power_samples': len(power_samples),
        'avg_power_w': round(avg_power, 2),
        'peak_power_w': round(peak_power, 2),
        'total_energy_j': round(total_energy_j, 2),
        'energy_precise_j': round(energy_precise, 2),
    }

def main():
    results = []
    total_runs = sum(len(quants) for quants in MODELS.values()) * len(TOKEN_LENGTHS) * NUM_RUNS
    current_run = 0
    
    print(f"{'='*70}")
    print(f"Quantization-Energy Benchmark")
    print(f"Total runs: {total_runs}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")
    
    for model_name, quants in MODELS.items():
        for quant_name, gguf_file in quants.items():
            model_path = os.path.join(MODEL_DIR, gguf_file)
            
            if not os.path.exists(model_path):
                print(f"SKIP: {model_path} not found")
                continue
            
            model_size_gb = os.path.getsize(model_path) / (1024**3)
            
            for max_tokens in TOKEN_LENGTHS:
                for run_num in range(1, NUM_RUNS + 1):
                    current_run += 1
                    print(f"\n[{current_run}/{total_runs}] {model_name} {quant_name} "
                          f"tokens={max_tokens} run={run_num}")
                    
                    try:
                        result = measure_single_run(model_path, max_tokens, PROMPT)
                        
                        record = {
                            'model': model_name,
                            'quantization': quant_name,
                            'model_size_gb': round(model_size_gb, 2),
                            'max_tokens': max_tokens,
                            'run_number': run_num,
                            'platform': 'Apple M4 Pro',
                            **result
                        }
                        results.append(record)
                        
                        print(f"  Energy: {result['total_energy_j']:.1f}J | "
                              f"Power: {result['avg_power_w']:.1f}W | "
                              f"Time: {result['elapsed_s']:.1f}s | "
                              f"Speed: {result.get('tokens_per_sec', 'N/A')} tok/s")
                        
                        # Save incrementally
                        with open(os.path.join(RESULTS_DIR, 'quant_energy_benchmark.json'), 'w') as f:
                            json.dump(results, f, indent=2)
                            
                    except Exception as e:
                        print(f"  ERROR: {e}")
                        results.append({
                            'model': model_name,
                            'quantization': quant_name,
                            'model_size_gb': round(model_size_gb, 2),
                            'max_tokens': max_tokens,
                            'run_number': run_num,
                            'platform': 'Apple M4 Pro',
                            'error': str(e)
                        })
                    
                    # Brief cooldown between runs
                    time.sleep(1)
                
                # Longer cooldown between configs
                time.sleep(3)
    
    print(f"\n{'='*70}")
    print(f"COMPLETE: {len(results)} runs")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Results: {RESULTS_DIR}/quant_energy_benchmark.json")
    print(f"{'='*70}")

if __name__ == '__main__':
    main()
