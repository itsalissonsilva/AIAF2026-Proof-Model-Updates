# Structural invariants research

[Publication phase](publication/README.md) adds real-transformer certificates, adaptation experiments, and a LaTeX manuscript.

[Scientific state and audit](AUDIT.md) · [Literature review](LITERATURE.md) · [Roadmap and evaluation protocol](PROTOCOL.md) · [Mathematics and certificate design](THEORY.md) · [Research log](LOG.md) · [Manuscript draft](MANUSCRIPT.md) · [Collaborator brief](PROGRESS.md)

The historical baseline is the repository at a31aefd. See [STUDY.md](../STUDY.md) for the original protocols and [artifacts/gpu](../artifacts/gpu/) for the saved inputs to the reanalysis. This directory contains the ongoing structural-invariant program.

## Reproduce the local work

Run from the repository root with Python 3.11 or later. The local runs used Python 3.14, NumPy 2.4.2, SciPy 1.17.1, Matplotlib 3.10.8, PyTorch 2.10.0+cpu, Transformers 4.57.6 and Safetensors 0.7.0. The cached checkpoints, input CSVs and historical bases can be read from another checkout. The input files should match the checksums in the result JSON.

```powershell
$assets = 'C:/path/to/local/hacka-neuron/data'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OPENBLAS_NUM_THREADS = '4'
python research/reanalyze.py --artifacts artifacts/gpu --output research/results/historical.json
python research/exact_bounds.py --output research/results/exact_bounds.json
python research/geometry.py --dtype float32 --model "$assets/models/Qwen3-1.7B" --harmful "$assets/prompts/data/harmful-behaviors.csv" --harmless "$assets/prompts/data/benign-behaviors.csv" --historical-basis "$assets/rule/qwen3-1.7b/bases256.safetensors" --output research/results/geometry.json
python research/figures.py --results research/results --output research/figures
```

Use [geometry_config.json](geometry_config.json) for the token, layer, rank and split settings. Geometry output includes singular values, pairwise principal angles, overlap, held-out explained energy, and provenance hashes. Historical bases may share some prompts with the new evaluation split. The exact experiment reports rationally verified inequalities with decimal display values. Its measured resource fields vary across runs.

With the pinned Lean 4.16.0 toolchain, build and run from the repository:

```powershell
Push-Location lean
lake build
lake build PCMU
Pop-Location
$env:PYTHONPATH = (Resolve-Path src).Path
python -P src/test_rule.py
```

The new Lean lemma composes supplied scalar bounds. See [THEORY.md](THEORY.md) for the operator inequalities and the required connection to checkpoint semantics.

The spectral diagnostic can read an unmerged ordinary LoRA from a cached PEFT directory. Its basis input must contain the historical Qwen site keys. Use the revisions and content digests recorded in [adapter_spectrum.json](results/adapter_spectrum.json) to identify the inputs.

```powershell
$adapter = 'C:/path/to/cached/adapter'
$qwen8bBasis = 'C:/path/to/qwen3-8b/bases256.safetensors'
python research/adapter_spectrum.py --adapter "$adapter" --basis "$qwen8bBasis" --layers 0 17 35 --output research/results/adapter_spectrum.json
```

For the Gemma pilot, identify a local snapshot of [Gemma-3-270M-IT](https://huggingface.co/google/gemma-3-270m-it) at revision ac82b4e820549b854eebf28ce6dedaf9fdfa17b3 and use the second geometry config.

```powershell
$gemma = 'C:/path/to/cached/gemma-3-270m-it/snapshot'
python research/geometry.py --dtype float32 --model "$gemma" --model-label Gemma-3-270M-IT --config research/geometry_gemma_config.json --harmful "$assets/prompts/data/harmful-behaviors.csv" --harmless "$assets/prompts/data/benign-behaviors.csv" --output research/results/geometry_gemma.json
```
