# Wiring between the refusal neurons

**Weight-level only.** These are direct-path "synapses" through the residual stream, computed from the weights with no forward pass.

For an earlier neuron *i* (layer *a*) and a later neuron *j* (layer *b* > *a*), the edge weight is the cosine between *i*'s output vector and *j*'s input weights:

- `gate edge = cos(down_proj_a[:, i], gate_proj_b[j, :] ⊙ norm_b)`
- `up edge = cos(down_proj_a[:, i], up_proj_b[j, :] ⊙ norm_b)`

where `norm_b` is layer *b*'s `post_attention_layernorm` weight. This ignores attention, the neurons in between, and RMSNorm's input scaling.

| File | Nodes / edges | Edge rule |
|---|---|---|
| [`tested_54.json`](tested_54.json) | the 54 causally tested neurons / 69 edges | \|cos\| above the 99.9th percentile of the source neuron's cosines with 400 random neurons per later layer |
| [`neighbourhood_291.json`](neighbourhood_291.json) | the 54 tested + 237 untested neighbours / 553 edges | the 8 strongest links per tested neuron and direction, searched over all 172,032 neurons; \|cos\| ≥ 2 × the source's 99.9th percentile |

Each node carries its catalog labels; tested nodes also carry ablation effects, refusal-direction alignment and a logit-lens readout.

**What it shows:**
- The decision neurons form a chain: L10 n244 → L13 n3270 → L16 n2079, with L15 n1109 feeding L16 and L17. L13 n3270 is the most connected tested neuron.
- The apology neurons form a second chain: L19 n3328 → L21 n4384 → L25 n2645.
- Several untested neurons wired to the registry track who is speaking ("I / my / myself", "you / your").

Interactive map (claude.ai, team access): https://claude.ai/artifact/VdQDYRY2beKuopZ3c33MBU. Scripts: `src/connectome.py`, `src/connectome_all.py`.
