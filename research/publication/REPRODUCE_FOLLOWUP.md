# Follow-up reproduction

The [study design](FOLLOWUP.md) separates the initial five paired seeds and the five later replication seeds. The latter use different reviews for development and test and different requests for the output comparisons. Both panels share a rank-16 fitting basis and 96 training examples. The second design followed inspection of the first. These studies are exploratory.

## Recompute the saved comparisons

Use Python with NumPy and Matplotlib from this directory. The JSON files retain per-item outcomes, seed identifiers, splits and the paired comparisons. Only IDs and aggregate or coded measurements from the generation study are kept.

```powershell
python summarize_followup.py --results results
python audit_results.py replicate
python audit_results.py integer_vocab
python validate_replication.py integer_rows
python audit_results.py one_block
python validate_replication.py trained_block
python validate_replication.py trained_block_linear
python audit_results.py responses
python paired_figure.py
Push-Location ../../lean
lean --run Vocabulary.lean ../research/publication/results/vocabulary_witnesses.json
lean --run Vocabulary.lean ../research/publication/results/row_witnesses.json
Pop-Location
```

The first panel uses a fixed input factor for each fit and a ball in the output factor. The second uses the learned input row space with the same effective Frobenius budget in each pair. The manuscript gives the integer bounds and proof boundary. Lean checks positive records under the inequalities supplied by the producer. The Python audits also check denominators, ordering, identifiers and agreement with the screening runs. A failed radius comparison is inconclusive.

## Repeat the GPU measurements

Run the scripts from this directory on a single A10G with the PyTorch 2.6.0 CUDA 12.4 runtime, Transformers 4.57.6, pandas 2.3.3, PyArrow 22.0.0 and NumPy below 2.3. Use a writable /tmp/pcmu-data and access to public Hugging Face assets. The scripts pin model and dataset revisions in the imported capture and cloud modules. Training runs use CUDA float32 with highest matmul precision. The first panel selects at development cross entropy. The replication selects at development accuracy with an additional loss sensitivity comparison. The separate integer programs repeat training, capture and selection before checking the activations. The raw logs below are local scratch data.

```bash
python -u qwen_followup.py > qwen.log
python -u summarize_followup.py --results results --log qwen.log
python -u integer_vocab.py > integer.log
python audit_results.py integer_vocab --log integer.log
python -u replicate.py > replicate.log
python audit_results.py replicate --log replicate.log
python -u integer_rows.py > rows.log
python validate_replication.py integer_rows --log rows.log
python -u responses.py > responses.log
python audit_results.py responses --log responses.log
```

Regenerate all corresponding records together when changing hardware or software. Small changes in kernels can affect repeated singular vectors or selected checkpoints. The reproduction audit checks exact factor hashes for the first panel. For the second it matches selections, predictions, norms, winners and coverage, and stores hashes for the integer replay.

## Cross one active Gemma block

Use an authorized snapshot of the Gemma checkpoint in the original protocol. The reported CPU jobs used the same container as the GPU studies. Prepare anchor_ids.json from the [original trace](README.md) by saving anchor_test.keys as keys and anchor_pair_ids as pairs using their array tolist methods. From this directory, with the original trace at trace.npz, run the following extraction.

```bash
python -c "import numpy as np, json, pathlib; t=np.load('trace.npz',allow_pickle=False); pathlib.Path('anchor_ids.json').write_text(json.dumps(dict(keys=t['anchor_test.keys'].tolist(),pairs=t['anchor_pair_ids'].tolist())))"
```

The original down-projection factors for the relocation study are in results/depth_adapter.npz. The wrapper reconstructs the readout from the tied embeddings. The wrapper reads the two relocation inputs from the results directory.

```bash
python -u block_cloud.py > block.log
python audit_results.py one_block --log block.log
python -u trained_block.py > trained.log
python validate_replication.py trained_block --log trained.log
python -u trained_block.py --degree 1 > linear.log
python validate_replication.py trained_block_linear --log linear.log
```

The CPU study follows the full adapter scaling interval with one shared variable. It tests the last attention query against every valid preceding key, applies the final feedforward block, and compares the signed readout with independent model evaluations at five scales. It uses binary64 Taylor coefficients and truncation bounds. Numerical rounding remains outside this experiment. The new training run uses plain rank-four adapters with 24 AdamW steps at the penultimate down projection. Its 64-item test reuses the original Gemma pilot. These endpoints are token comparisons.

To rebuild the manuscript, regenerate the paired figure and run Tectonic on paper/main.tex. The PDF delivered here is the compiled main.pdf renamed to manuscript.pdf.
