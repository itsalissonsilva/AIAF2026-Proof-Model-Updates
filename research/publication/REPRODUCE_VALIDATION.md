# Reproducing the validation studies

Run the commands in this directory. The stored records suffice for the checks below. I used Python 3.14 for local replay, NumPy, pytest and the Lean toolchain pinned in the repository. SciPy is needed for searching for new witnesses. Leave Python assertions enabled.

```text
python -m pytest -q -p no:cacheprovider test_pair.py test_suffix.py ../test_exact_bounds.py
python validate_program.py
python program_audit.py
```

The validation script copies the results to a temporary directory, deletes each scratch output before regenerating it, and compares the recomputed values with the published values. It runs both comparison implementations, checks the independent panel and runs the Lean tests, including malformed input. Its Python-only option omits Lean. The archive audit independently regenerates the earlier summaries and Lean inputs and runs the previous checkers. The recorded [audit](results/archive_audit.json) is for the research tree at c1d1816 before adding this series. Timing and file digests can differ with line endings and machine. The archived audit combines the successful original steps with the corrected pytest runs and additional suffix checks. The earlier unittest invocations collected zero tests and are excluded. I compare JSON numbers with relative tolerance 1e-11 and absolute tolerance 1e-12 for floating output. Integer witnesses must match exactly.

## Individual checks

```text
python pair_decisions.py
python pair_summary.py
python recheck_pair.py
python pair_inference.py
python test_centered.py
python holdout_analysis.py
python read_analysis.py
python norm_analysis.py
python confirm_analysis.py
python retry_analysis.py
python matched_analysis.py
python matched_analysis.py --fixed
```

The two sign panels use the same projector construction. The original panel checks reference digests against the earlier captures. The additional panel checks that the discovery unit is unchanged, all fits use unique digests, the matrices fit their common budgets and prompt texts do not recur. To search again, run the following in a disposable copy after the first command above. Optimizers may find different admissible matrices and interval subdivisions. Acceptance depends on exact verification.

```text
python pair_dual.py --search
python pair_optimize.py
python pair_summary.py
python recheck_pair.py
python holdout_analysis.py --search
```

## GPU reproduction

The [run ledger](results/program_runs.json) gives application times, identifiers, image and version choices. I used a single A10G per job with PyTorch 2.6, CUDA 12.4, NumPy below 2.3, pandas 2.3.3, pyarrow 22.0.0, requests and sentencepiece. Model and dataset revisions are in the capture modules referenced by each script. Use separate environments for the two Transformers versions. Each program writes structured log lines to standard output. Use UTF-8 text and keep diagnostics separate. The adapters are regenerated from seed. The exact evidence is for the reference run, since changing CUDA or library versions can change activations.

For Qwen3.5 use Transformers 5.3.0. Run each of the following scripts using Python, save its stdout to a log named after the script and recover the compressed records with the last command.

```text
python read_replication.py > read_replication.log
python norm_replay.py > norm_replay.log
python confirm_read.py > confirm_read.log
python pair_statistics.py > pair_statistics.log
python pair_holdout.py > pair_holdout.log
python mech_records.py read_replication.log norm_replay.log confirm_read.log pair_statistics.log pair_holdout.log
```

For Qwen3-1.7B use Transformers 4.57.6. The response retry expects the earlier results/responses.json and writes only lengths, stopping indicators, digests and judge labels. No generated reply text is needed by the analyzer. The first attempt at the matched study stopped on a token check before evaluation. The corrected producer requires each answer including its leading space to decode exactly and checks the entire tokenized prefix.

```text
python completion_retry.py > retry.log
python retry_analysis.py retry.log
python joint_matched.py > matched.log
python joint_records.py matched.log results/joint_matched.json
python joint_fixed.py > fixed.log
python joint_records.py fixed.log results/joint_fixed.json
```

Use the individual analysis commands after recovery. The two-site replays install both additions in the full model and compare endpoint winners with the suffix implementation. Lean checks dyadic coverage and positivity of the supplied integer floors. The cubic enclosure and the computation of those floors remain numerical. See the [original multi-layer guide](REPRODUCE_JOINT.md) and [memory read guide](REPRODUCE_MECHANISM.md) for their dependencies.

## Paper

The command `python validation_figure.py` uses Matplotlib to regenerate the validation figure from the summaries. From the paper directory run `tectonic main.tex` with the TeX support bundle available. The tracked manuscript.pdf is the resulting main.pdf. The appendix states the inequality used in the numerical search and the exact acceptance conditions.
