# Collaborator brief · December 2026

## Publication phase · 14 December 2026

Real Gemma and Qwen updates now have fixed-trace suffix certificates. The Gemma checker certified 964 of 966 positive token-pair decisions, and the directional factor-family certificate covered 361 cases. The deeper scalar bounds remained inconclusive. A one-seed Qwen response test also remained inconclusive. [Publication-phase collaborator brief](publication/COLLABORATOR.md), [LaTeX manuscript](publication/paper/main.tex)

## Earlier findings

**Research question.** Which checkable constraints on neural network updates preserve a particular computation while leaving room to learn?

- **Empirical lead.** Across three historical Qwen cases, protecting chat-template tokens instead of request-content tokens improved short-response harmful refusal by 28 to 44 percentage points, despite lower overlap with the historical full-prompt basis. Harmless refusals increased in some conditions. The 192-token evaluation shows substantial losses after a change to the response prefix. [Reanalysis](results/historical.json)
- **Matched-token pilot.** On the same 100 prompts in Qwen3-1.7B and Gemma-3-270M-IT, rank-16 template bases explained 96.6–98.0% of the opposite class's held-out template energy. Harmful-to-harmless content transfer was 56.0% on Qwen and 71.8% on Gemma. Shared token identity, position, role or instruction following could account for the pattern. [Qwen geometry](figures/heldout-geometry.pdf), [Gemma geometry](figures/heldout-geometry-gemma.pdf)
- **Mathematical result.** The layer bound decomposes perturbation into protected action, off-subspace leakage and upstream activation drift. On small exact residual networks, the split Frobenius bound certified 117/128 positive margins compared with 22/128 for the unsplit bound. The scalar propagation and strict-margin step compile in Lean. [Derivation](THEORY.md), [Case results](results/exact_bounds.json)
- **Checker audit.** All 57 existing synthetic tests passed after rebuilding with the pinned Lean toolchain. Artifact identity, policy threshold derivation and end-to-end rounding need to be verified before treating the historical whole-model test as a deployment certificate. [Audit](AUDIT.md)

External collaboration would be most valuable on three questions. First, can matched causal interventions distinguish a chat-role or instruction-following mechanism from a refusal-specific one? Second, can a verified bound keep enough precision through a real transformer block to certify a useful fraction of fixed-input margins? Third, what paired judge calibration and capability matching should serve as the confirmatory benchmark? [Protocol](PROTOCOL.md), [Manuscript draft](MANUSCRIPT.md)
