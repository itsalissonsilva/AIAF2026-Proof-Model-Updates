# Research log

## 001 · 2026-12-13 · Baseline and feasibility

Pinned a clean research worktree to the available origin/main reference a31aefd. Read the main histories and artifacts and inspected the local GPU branch and separate math write-up. The research direction is structural and compositional stability. The existing agent-edit and STaR records remain historical. [Audit](AUDIT.md)

Identified two empirical explanations that the existing design could not distinguish: shared chat-format machinery and safety-specific computation conditioned on the content. The full-prompt sampling procedure was position-weighted and the content and template fits had unequal token pools. Chose a frozen-model geometry pilot with balanced prompts and token counts, and a small exact test of whether explicit leakage improves certificate tightness. The historical aggregate overlap itself was an inadequate performance surrogate.

## 002 · 2026-12-13 · Archived metrics and proof prototype

Recomputed the published results from the saved metrics and generated exploratory contrasts. The template-minus-content harmful-refusal effect was +43.8, +28.1 and +30.2 points across the three Qwen checkpoints in order of 1.7B, 8B and 7B. Content overlapped more with the historical full basis in every case. Conditional prompt bootstrap intervals and intervals across training seeds answer different questions and are preserved in the machine-readable output. The baseline Lean build passed all 57 checker tests. The compositional Lean module compiled with the pinned version. [Historical metrics](results/historical.json), [Audit](AUDIT.md)

Verified exact margin inequalities for 128 tiny residual ReLU cases. The assessed examples deliberately had stronger off-subspace modifications. Under high leakage, 54/64 cases certified with a split Frobenius bound and 58/64 under split spectral, versus 13/64 with an unsplit Frobenius bound. The small results justify benchmarking a real block before deep propagation. [Exact cases](results/exact_bounds.json)

## 003 · 2026-12-13 · Frozen activations and one archived adapter

Completed a matched-token, prompt-disjoint geometry diagnostic on Qwen3-1.7B and Gemma-3-270M-IT. All four splits used identical prompt IDs across the two models. At rank 16 on 11 common sites per model, harmful and harmless template bases explained 96.6–98.0% of one another's held-out normalized energy. The harmful-to-harmless content transfer was 56.0% and 71.8%, respectively. This result was obtained using the original templates, and motivates a controlled intervention that independently varies role, token identity and position. [Qwen geometry](results/geometry.json), [Gemma geometry](results/geometry_gemma.json)

The sampled Qwen3-8B archived adapter had a median 0.76% of its unmerged Frobenius update norm on the protected rank-256 basis and a median above 99.99% on its orthogonal complement. The two norms were computed independently per matrix. A low absolute protected ratio does not give a bound on activation leakage or on the historic relative threshold. [Raw adapter diagnostic](results/adapter_spectrum.json)

## Compute ledger

| Resource | Availability and action | Current expenditure |
|---|---|---:|
| Local CPU | PyTorch CPU build, cached weights and prompt files. Used for geometry, artifact reanalysis, exact arithmetic, plots and Lean builds. | No cloud spend |
| Local GPU | CUDA unavailable to the installed PyTorch build. | None |
| Hugging Face | The authenticated Hub endpoint returned success. Billing redirected the API session to sign-in, and the desktop browser connection timed out. The live prepaid balance remains unverified. | $0 |
| OpenRouter | Read-only retry verified both the account balance and the capped key's remaining limit. No inference calls were made. | $0 |

No resources were spent on the historical agent loops. Check live Hugging Face prepaid credits and actual job rates before any paid run. For later jobs record duration, hardware, actual invoice or metering, job and artifact IDs, stop reason, and retries. [Hugging Face Jobs billing](https://huggingface.co/docs/hub/main/en/jobs-pricing), [OpenRouter credits API](https://openrouter.ai/docs/api/api-reference/credits/get-credits)

The CPU has AVX2 and a slow BF16 multiplication path. Re-ran the geometry forward passes using float32 with the same cached source weights, prompts and settings after a local 100×2048 by 2048×2048 matrix multiplication took about 0.11 seconds in float32 and 37 seconds in BF16 in one timing probe. This probe was for execution choice and was run with other CPU jobs active.

## 004 · 2026-12-14 · Publication research on Gemma and Qwen

Ran matched Gemma adaptation, developed exact conditional suffix certificates, and tested genuinely trained distributed Gemma updates and terminal Qwen adapters. The new record includes the response probe, depth failures, GPU expenditure, the exact Lean obligations, and the manuscript. [Publication-phase research log](publication/NOTES.md)
