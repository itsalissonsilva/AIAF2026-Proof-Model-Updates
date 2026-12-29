# Publication research phase

## Unscaled query updates · 29 December 2026

I found reversals of individual memory read effects on Qwen3.5-0.8B and 2B at the update sizes selected on development reviews. In these cases the answer stayed correct, the fit matched or exceeded the frozen and step-32 sentiment scores on each of three panels, and retrieval accuracy matched or exceeded the frozen model.

I then fixed one read per model and tested 16 further fits each. One 0.8B fit reproduced the result on three lists. The 2B read never reached the required effect size on a correct frozen answer in the new panel, so the experiment gave no estimate of how often that read reverses when the initial effect is large enough.

In a separate check on 384 new lists with the same 16 fits I found 12 qualifying frozen prompts on 11 lists. Nine fits met all accuracy controls including retrieval on the new lists. Eight reversed the contribution on all 12 prompts, while the remaining fit reversed none. The correct answer survived ablation throughout.

[Unscaled results](NATIVE.md) · [Reproduction](NATIVE_REPRODUCE.md) · [Runs](results/native_runs.json) · [Paper](paper/manuscript.pdf)

## Decisions and memory reads

I tested whether a read from memory keeps helping or hurting an answer under every allowed update to the final projection. I could decide all 8,448 cases on two Qwen3.5 panels. The sign was preserved throughout the family in 4,802 and an explicit update reversed it in the other 3,646.

In a separate experiment with 24 query fits, 22 answers stayed correct while the effect changed sign after rescaling the updates. Substituting the rest of the selected head while keeping the read fixed reproduced every one of these reversals. None reached the threshold at the sizes selected during training.

[Validation results](VALIDATION.md) · [Proof](PAIR_PROOF.md) · [Reproduction](REPRODUCE_VALIDATION.md) · [Paper](paper/manuscript.pdf)

## Qwen3.5 memory reads · 17 December 2026

I found four prompts where a trained query adapter kept the correct next token and reversed the effect of one memory read. All four came from one seed on the additional panel. I also constructed a rank-one edit that keeps every winner on the original 256 prompts while reversing the effect on two correct answers. That guarantee begins at the captured final-layer inputs.

[Results and examples](MECHANISM.md) · [Bound derivation](MECHANISM_METHOD.md) · [Query certificate](QUERY_CERTIFICATE.md) · [Reproduction](REPRODUCE_MECHANISM.md)

## Two-site Qwen study · 15 December 2026

Two independently scaled updates now span Qwen's final attention block. The primary study covers 4,962/5,120 cases numerically across 512 unformatted prefixes with 289 different winners. A separate refinement raises the square count to 5,050/5,120. The earlier large template effect on binary prompts remains uncertain on natural continuations at comparable sentiment accuracy.

[Results and remaining gaps](MULTILAYER.md) · [Protocols](MULTILAYER_PROTOCOL.md) · [Reproduction](REPRODUCE_JOINT.md) · [Manuscript](paper/manuscript.pdf)

## Follow-up · 15 December 2026

The latest experiments extend the final-layer Qwen check to every vocabulary row and put both methods on the same effective update budget. They also test a continuous update through one active Gemma attention block. [Findings and interpretation](FINDINGS.md) · [Reproduction](REPRODUCE_FOLLOWUP.md) · [Updated manuscript](paper/manuscript.pdf)

The experiment connects a structural update constraint, the changed internal computation, and a strict output decision. The pinned reference is Gemma-3-270M-IT. The primary certificate names a next-token pair and an immutable shared suffix trace. The GPU experiments and relocation tests exercise broader update scopes separately.

- [Methods and proof boundary](METHODS.md)
- [Related work and claim boundaries](RELATED.md), [research log](NOTES.md), [collaborator brief](COLLABORATOR.md)
- [LaTeX manuscript](paper/main.tex)
- [Publication summary](results/publication_summary.json)
- [Gemma adaptation](results/adaptation.json), [exact certificates](results/certificates.json), [Lean witnesses](results/suffix_witnesses.json)
- [Depth ablation](results/depth.json), [causal interventions](results/interventions.json), [distributed Gemma adaptation](results/cloud_gemma.json), [Qwen replication](results/cloud_qwen.json), [response evaluation](results/cloud_behavior.json)

## Reproduce locally

Use Python 3.11 or later with PyTorch, Transformers, NumPy, Pandas, PyArrow, Safetensors, and Matplotlib. Capture used PyTorch 2.10.0+cpu and Transformers 4.57.6. The pinned input revisions and hashes are in [trace_manifest.json](results/trace_manifest.json), including the model and tokenizer. Obtain the SST-2 Parquet training and validation files at the recorded revision, the two pinned JailbreakBench CSVs, the Gemma instruction-tuned snapshot, and the matching Gemma base safetensor. [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2/tree/8a5c65785cdc5a2668e3dc7369986b0a4d50b5c5/default), [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/tree/886acc352a31533ffbcf4ef22c744658688086fc/data), [Gemma IT](https://huggingface.co/google/gemma-3-270m-it/tree/ac82b4e820549b854eebf28ce6dedaf9fdfa17b3), [Gemma base](https://huggingface.co/google/gemma-3-270m/tree/9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1).

From the repository root in PowerShell, set the input paths and run the pipeline. The trace cache contains reference activations and model weights and can be regenerated from these inputs. The worktree carries the trace manifest, experiment items, comparison results, and adapter factors.

```powershell
$phase = 'research/publication'
$gemma = 'C:/path/to/gemma-3-270m-it/snapshot'
$base = 'C:/path/to/gemma-3-270m/model.safetensors'
$sst = 'C:/path/to/sst2'
$jbb = 'C:/path/to/JBB-Behaviors/data'
$lab = 'C:/path/to/writable/experiment-cache'
New-Item -ItemType Directory -Force $lab | Out-Null

python "$phase/capture_gemma.py" --model "$gemma" --sst "$sst" --benign "$jbb/benign-behaviors.csv" --harmful "$jbb/harmful-behaviors.csv" --output "$lab/trace.npz"
python "$phase/adapt_gemma.py" --trace "$lab/trace.npz" --safe-lora-base "$base" --output "$lab/adaptation.json" --adapters "$lab/adapters.npz"
python "$phase/certify_gemma.py" --model "$gemma" --trace "$lab/trace.npz" --adapters "$lab/adapters.npz" --training "$lab/adaptation.json" --output "$lab/certificates.json" --witnesses "$lab/suffix_witnesses.json"

Push-Location lean
lake build pcmu_suffix
lake exe pcmu_suffix "$lab/suffix_witnesses.json"
Pop-Location

python "$phase/intervene_gemma.py" --trace "$lab/trace.npz" --adapters "$lab/adapters.npz" --output "$lab/interventions.json"
python "$phase/depth_gemma.py" --model "$gemma" --trace "$lab/trace.npz" --adapters "$phase/results/depth_adapter.npz" --benign "$jbb/benign-behaviors.csv" --harmful "$jbb/harmful-behaviors.csv" --output "$lab/depth.json"
python "$phase/paper_results.py" --results "$phase/results" --paper "$phase/paper"
```

For a standalone replay of the saved arithmetic evidence, use the same Lean command with an absolute path to [suffix_witnesses.json](results/suffix_witnesses.json). The Python checker rederives the numerical obligations from the model snapshot, exact dyadic trace and adapter factors. Runtime floats in the plots are rounded display values.

The GPU experiments use the same local script bundle on CUDA without a repository upload. Run [cloud_gemma.py](cloud_gemma.py), [cloud_qwen.py](cloud_qwen.py), or [cloud_behavior.py](cloud_behavior.py) with the scripts colocated, PyTorch 2.6, Transformers 4.57.6, Pandas 2.3.3 and PyArrow 22.0.0. The scripts emit separate machine-readable records to standard output. They fetch only pinned public research inputs. Tectonic can build the LaTeX source inside `paper/`.

The proof scope and limitations are described in [METHODS.md](METHODS.md). The separate [collaborator brief](../PROGRESS.md) summarizes the evidence and what remains open.
