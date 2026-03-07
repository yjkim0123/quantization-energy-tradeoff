# Software Eats Hardware: Framework Choice Dominates Quantization in LLM Energy Efficiency on Apple Silicon

This repository contains the code and data for our paper comparing energy efficiency across three inference frameworks (llama.cpp, Ollama, MLX) for quantized LLM inference on Apple M4 Pro.

## Key Finding

**Framework choice has a larger impact on energy efficiency (up to 2.4×) than quantization level (up to 1.3×).**

MLX at 8-bit outperforms llama.cpp at 4-bit in energy per token across all tested models.

## Repository Structure

```
code/           # Benchmark scripts
  04_bench_simple.py      # Initial speed benchmark (llama.cpp)
  06_full_benchmark.py    # Speed + perplexity (llama.cpp)
  07_energy_only.py       # Energy measurement (llama.cpp)
  08_ollama_bench.py      # Ollama benchmark
  09_mlx_bench.py         # MLX benchmark
  10_make_figures.py      # Figure generation
results/        # Raw measurement data (JSON)
  full_benchmark.json     # llama.cpp speed + PPL
  energy_benchmark.json   # llama.cpp energy
  ollama_benchmark.json   # Ollama results
  mlx_benchmark.json      # MLX results
data/           # WikiText-2 test set
paper/          # LaTeX source and figures
```

## Hardware

- Apple Mac mini (Late 2024), M4 Pro, 24 GB unified memory
- macOS 15.3.2

## Frameworks

| Framework | Version |
|-----------|---------|
| llama.cpp | b8190 (49a7564) |
| Ollama | 0.17.5 |
| MLX (mlx-lm) | 0.30.7 |

## Models

- Phi-3-mini-4k-instruct (3.8B)
- Llama-3.2-3B-Instruct (3.2B)
- Mistral-7B-Instruct-v0.3 (7.2B)

## Citation

```bibtex
@article{kim2026software,
  title={Software Eats Hardware: Framework Choice Dominates Quantization in LLM Energy Efficiency on Apple Silicon},
  author={Kim, Yongjun and Sun, Eun Jung},
  journal={IEEE Access},
  year={2026}
}
```

## License

MIT
