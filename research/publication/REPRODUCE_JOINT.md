# Reproducing the two-site experiments

Start in `research/publication`. The repository includes the complete emitted fit grids, fitted tensor SHA-256 digests, predictions, normalized clearances, per-item flags, dyadic leaves and timings in `results/joint_*.json`. Pilot prefixes are never included in the reported samples. Item keys encode source, pinned file row, cut index and the SHA-256 hash of 40 little-endian int32 token IDs. The target and winning IDs are included. Recover full prefixes with `two_sites.completions` from the pinned public sources. No private prompts, credentials or complete source documents are required.

## CPU analysis

Run with Python and NumPy, plus Matplotlib for the figure. Keep assertions enabled. The JSON outputs are overwritten by the analysis commands.

```powershell
python summarize_joint.py
python summarize_joint.py --run joint_news --methods plain template random
python summarize_joint.py --run joint_topics --methods plain template random
python audit_joint.py
python pending_joint.py
python summarize_refine.py
python joint_figure.py
```

Each summary checks the paired seeds, development selection including loss tie breaks, panel sizes, nonzero norms, budgets, finite floors, agreement with six probes and membership of the positive leaves in the indicated cover. The second and third runs check against all earlier panels. The replay audit compares regenerated adapter hashes, measured endpoint predictions and explicit adverse changes. Bootstrap intervals use the method in `summarize_followup.py` with seed 7829. All arms share resampling indices within a reported contrast.

From the repository's `lean` directory with the pinned Lean toolchain, run

```powershell
lean --run ScaleCover.lean ../research/publication/results/joint_main_covers.json
lean --run ScaleCover.lean ../research/publication/results/joint_news_covers.json
lean --run ScaleCover.lean ../research/publication/results/joint_topics_covers.json
lean --run ScaleCover.lean ../research/publication/results/joint_refine_covers.json refined
```

Each entry covers one property on one example for a specific seed and method. The two properties overlap. The main file has 7,173 covers, comprising 4,962 rectangles and 2,211 wider families. Lean proves that ordered, positive adjacent pieces cover the unit interval, assuming their numerical lower bounds. The executable also rejects empty files and duplicate identifiers. The checker does not evaluate attention, reconstruct the vocabulary matrix, verify hashes, or prove the floating-point implementation.

## Regenerating measurements

The runs used a single NVIDIA A10G per job, PyTorch 2.6.0 with CUDA 12.4, Transformers 4.57.6, Pandas 2.3.3, PyArrow 22.0.0, NumPy below 2.3 and SentencePiece. Use a Linux CUDA environment with sufficient memory and public Hugging Face access. The container was `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel`. The script reads its pinned revisions in `cloud_qwen.py`, `capture_gemma.py`, `cloud_gemma.py`, `two_sites.py` and `news_task.py`. Run these commands in a fresh scratch copy if preserving published output. Capture standard output as UTF-8. The commands below use a Linux shell.

```bash
mkdir -p work
python -u depth_screen.py > work/depth_screen.log
for name in joint_pilot joint_main joint_news joint_topics
do
  python -u joint_qwen.py "$name" > "work/$name.log"
  python joint_records.py "work/$name.log" "results/$name.json"
done
python -u joint_replay.py > work/joint_replay.log
python joint_records.py work/joint_replay.log results/joint_replay.json
python pending_joint.py
cp results/joint_pending.json pending.json
python -u joint_refine.py > work/joint_refine.log
python joint_records.py work/joint_refine.log results/joint_refine.json
```

The initial smoke test emits two RESULT records. The other GPU scripts emit metadata, fits, SHA-256 checked compressed measurement chunks and a final timing record. Timing and binary digests may differ across software and hardware. Reproduce in the same environment before comparing exact hashes. The two-topic run includes the full-model replay in its own records. The earlier two panels refit in a separate job. The replayed rank-one matrix uses a QR basis distinct from the enclosure's whitening calculation.

The post hoc run fixes eligibility in [pending_joint.py](pending_joint.py), repeats the training and original reference capture, and rescans all readout rows at the centre of each local polynomial. The original winner stays fixed. It allows 128 grid cells and stores all 129 endpoint probes. The refined Lean command checks the corresponding grid. The four accepted cover counts are 7,173, 4,891, 1,400 and 91. A single decision can satisfy two properties. Use the [run ledger](results/joint_runs.json) for timings and the balance change across overlapping jobs.

## Data and interpretation

- [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext) uses random non-heading test rows and cuts. [LAMBADA OpenAI](https://huggingface.co/datasets/EleutherAI/lambada_openai) uses English test passages at the last word boundary. A prefix must have 40 preceding tokens. A LAMBADA cut must agree with the tokenizer's offsets.
- [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) uses a hidden sentiment code. [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) uses a four-way topic code and a separate binary topic experiment. Label-code accuracy is conditional on the specified output alphabet. None of these scores is a standard full-context benchmark result.
- The natural continuation tests use every readout row. Reference choices are taken on the captured binary32 residual with the gain folded into a binary64 readout. A positive final RMS denominator leaves the ordering unchanged in real arithmetic.
- Each entry of `positive` is ordered as the two-scale rectangle, wider row-space family and radius-only rectangle. Records under 1 and 3 are first-order and cubic respectively. Probes use (0,0), (0,1), (0.5,0), (0.5,1), (1,0), (1,1). Replay triples at first scales 0, 0.5 and 1 contain the rival ID, pre-change normalized gap, projected activation norm and post-change normalized gap.
