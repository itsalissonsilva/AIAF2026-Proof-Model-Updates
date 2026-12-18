# Reproducing the Qwen3.5 intervention study

## Check the saved results on a CPU

From the repository root, use Python with NumPy and the Lean version pinned in the lean directory. Leave Python assertions enabled.

~~~sh
cd research/publication
python -X utf8 mech_verify.py
cd ../../lean
lean --run Intervention.lean ../research/publication/results/mech_witnesses.json
~~~

The Python command copies seven measurement files into a temporary directory. It recomputes the summaries, examples, intervals and witnesses, compares the saved integer fields exactly and allows absolute or relative error of $10^{-12}$ in floating summaries. The Lean command should report 3,840 comparisons, 2,114 paired numerator signs, zero separate signs, 1,062 corrected signs and 555 effects above 0.05 in absolute value. The 567,893-byte Lean input contains the bounds for each comparison. The result depends on the producer having computed those bounds correctly.

## Regenerate the measurements

I used a single NVIDIA A10G per job and the PyTorch 2.6.0 CUDA 12.4 cuDNN 9 development image. I loaded [Qwen3.5-0.8B at the pinned revision](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) in binary32, using SDPA and the PyTorch implementation of Gated DeltaNet. Both TF32 switches were off. The adapter task uses the training and validation files of [SST-2 at a fixed revision](https://huggingface.co/datasets/stanfordnlp/sst2/tree/8a5c65785cdc5a2668e3dc7369986b0a4d50b5c5/default). The validation file supplies separate development and evaluation subsets. The run records include the selected indices.

The following commands are for a fresh copy of the publication directory on a CUDA host. They replace the generated result files in that copy. Use the same hardware and libraries to compare digests. Differences in kernels or training can change the model tensors, in which case the digest checks should fail.

~~~sh
python -m pip install transformers==5.3.0 'numpy<2.3' pyarrow==22.0.0 requests sentencepiece
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
mkdir -p results
python -u mech_pilot.py > pilot.log
python -u mech_main.py > main.log
python mech_records.py main.log
python -u mech_cert.py > cert.log
python -u mech_query.py > query.log
python -u mech_local.py > local.log
python -u mech_stress.py > stress.log
python -u mech_extension.py > extension.log
python mech_records.py cert.log query.log local.log stress.log extension.log
python -u mech_replay.py > replay.log
python mech_records.py replay.log
python mech_analysis.py cert query
python mech_cases.py
python mech_local_check.py
python mech_stress_check.py
python mech_extension_check.py
python mech_replay_check.py
python mech_verify.py
~~~

Run the Lean command above to check the new witnesses. The pilot emits short JSON records directly. The other runs emit compressed chunks with offsets and SHA-256 digests. The recovery script checks every packed record before writing JSON. The stress job consumes the rank-one factors and trace digests from the primary job. The final replay identifies the four cases in the additional sample and refits seed 3881 independently.

## File guide

| File | What it records |
| --- | --- |
| [Primary sample](results/mech_main.json) | Prompts, token IDs, discovery candidates, controls, SST-2 indices, selection grids, effects and the rank-one factors |
| [Final projection bounds](results/mech_cert.json) | Sign, absolute gap floor, paired and separate losses, numerator cap, denominator change, lower and upper denominators in that order. All magnitudes use a common grid of $2^{-30}$. |
| [Query changes](results/mech_query.json) | Controlled edits, trained query fits and checks after folding the weights |
| [Query proof inputs](results/mech_local.json) | Scores, squared norms, Gram matrices and factor products on exact dyadic grids |
| [Targeted edit](results/mech_stress.json) | All winner gaps after the integer reduction, projection coefficients, endpoint numerators and squared denominators |
| [Additional sample](results/mech_extension.json) | The new prompts, selected adapter digests, all measurements and the independent replays |
| [Read substitutions](results/mech_replay.json) | Independent folded replays, donor coefficients and query proof inputs for the four trained reversals |
| [Jobs](results/mech_runs.json) | Job IDs, time limits in minutes, statuses, credit snapshots and pilot results |

The input and output dimensions for the final adapter can be recovered from the checkpoint. The two rank-one factors in the primary sample are base64-encoded, little-endian binary32 vectors, input first. Indices and layer numbers start at zero. An effect is always the intact target minus rival gap less the ablated target minus rival gap. An unchanged winner means agreement over the full vocabulary, including initially incorrect answers.

## Compute

The recorded prepaid balance went from US\$1.30082242 to US\$0.78414542, a decrease of US\$0.516677 across nine [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-pricing). This includes the pilot and a failed first attempt that used an incorrect dataset filename and stopped before fitting. Some jobs overlapped, so per-job changes in the balance cannot be added. The additional panel took 546 seconds and the four-case replay took 53 seconds.

The main run took 137 seconds inside the script and peaked at 3.45 GB of allocated GPU memory. The independent bound job took 87 seconds, including loading the checkpoint, generating the inputs and fitting the adapters again. Query adaptation took 216 seconds and peaked at 3.90 GB. The direct query sign run took 155 seconds and the targeted check took 61 seconds. These are elapsed job script times. They include different workloads and do not measure a speedup of certification over inference.
