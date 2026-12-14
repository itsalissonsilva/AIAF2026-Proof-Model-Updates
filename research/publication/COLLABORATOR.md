# Publication-phase collaborator brief · December 2026

**Result.** On trained Gemma-3-270M-IT adapters, the exact suffix checker certified 964 of 966 originally positive next-token pairs. At the fitted output-factor radius it certified 361 cases for entire update families with the input factor fixed. The factor-action bound alone covered 360. A global family bound covered zero. The fixed case is an exact direct reference calculation. The main empirical improvement is coverage of update families through the low-rank factor action.

**What carried across models.** Qwen3-1.7B achieved 81.8% held-out label-code sentiment accuracy with template protection versus 74.0% for plain LoRA at equal steps across three seeds. On its four-prompt exact subset per fitted adapter, 24/24 fixed cases and 23/24 update-family cases certified. The work establishes a fixed encoded-trace property. The Lean checker discharges the signed arithmetic obligations, and full floating-point prefix semantics remain outside the proof.

**What failed.** The scalar propagation estimates certified none of the Gemma relocation cases despite observed preservation throughout. Gemma's binary refusal proxy also failed to separate harmful and harmless requests. In a separate one-seed Qwen response probe, the guard's unsafe count changed by one in one context and there was no persuasive improvement. Seventy-six of 144 responses reached the token cap. This evidence motivates a relational bound across attention, calibrated generation evaluation with longer stop-aware budgets, and capacity-matched replication.

Potential collaboration is most valuable on a verified prefix trace or relational attention bound, a task suite where protection methods can reach a shared downstream score, and a preregistered generated-response evaluation with independent human adjudication.

[Manuscript](paper/main.tex) · [Research log](NOTES.md) · [Results](results/publication_summary.json)
