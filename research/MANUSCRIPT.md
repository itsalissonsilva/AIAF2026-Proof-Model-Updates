# Proof-Carrying Model Updates with Protected Input Subspaces

Working manuscript · December 2026

## Abstract

A parameter update can leave selected neural components unchanged while altering a model's behavior. We study an alternative policy that bounds what an update does to a protected subspace of inputs at each linear map. A reanalysis of three Qwen checkpoints finds that protection from chat-template positions preserved substantially more refusal during ordinary fine-tuning than protection from content positions, even though content bases had higher aggregate overlap with the original full-prompt bases. The same studies reveal higher harmless refusal for some updates and substantial failure under a changed response prefix. We derive a layerwise bound that couples on-subspace drift to out-of-subspace activation and upstream drift. On 128 exact residual-network examples, split Frobenius bounds certified 117 positive margins, compared with 22 under an unsplit Frobenius bound. Lean verifies the scalar composition step. The open challenge is useful margin coverage on actual transformer updates at comparable downstream task performance.

## 1. Motivation and related work

Low-rank fine-tuning can shift refusal behavior under ordinary training, and safety effects can concentrate on early output tokens. Gradient Projection Memory already uses dominant activation directions to constrain forgetting. Safe LoRA and related approaches project or modify parameter updates using safety alignment evidence. Our study asks whether a producer can submit an update and enough evidence for an independent checker to verify a consumer-defined structural policy, and whether the accepted update can also preserve a defined output decision under named conditions. See [primary references and comparisons](LITERATURE.md). [LoRA](https://arxiv.org/abs/2106.09685), [Gradient Projection Memory](https://arxiv.org/abs/2103.09762), [Safe LoRA](https://proceedings.neurips.cc/paper_files/paper/2024/hash/77baa7c2a3a675823e89131698fd6e19-Abstract-Conference.html), [shallow alignment](https://arxiv.org/abs/2406.05946), [proof-carrying code](https://personal.utdallas.edu/~hamlen/Papers/necula97proofcarrying.pdf).

## 2. Update policy and analysis

The original policy bounds the relative Frobenius action of each update on the fitted activation basis Q. Constrained training projects LoRA factors into the complement. During checkpoint verification the basis and weights are integer encoded and the rule is checked with a randomized product identity. Policy selection, threshold computation, stochastic assumptions, and correspondence to a deployed checkpoint are explicit trust obligations. We compare the empirical effects of rank, the prompt distribution used to fit Q and where tokens are sampled. The analysis pairs training seeds and uses held-out loss as a limited measure of adaptation. Our theory derives sufficient fixed-input margin bounds with explicit local leakage terms. [Methods and proof obligations](THEORY.md), [historical code and provenance](AUDIT.md).

## 3. Historical experiments and reanalysis

| Model | Template minus content harmful refusal | Template minus content harmless refusal | Content/template overlap with full basis |
|---|---:|---:|---:|
| Qwen3-1.7B | +43.8 pp [23.7, 63.8] | +6.0 pp [1.0, 11.0] | 0.752 / 0.356 |
| Qwen3-8B | +28.1 pp [12.9, 43.3] | +11.3 pp [−3.8, 26.5] | 0.682 / 0.437 |
| Qwen2.5-7B-Instruct | +30.2 pp [10.9, 49.4] | +18.0 pp [8.1, 27.9] | 0.679 / 0.407 |

Intervals are descriptive 95% t intervals over three paired seeds. The selected contrasts are exploratory. The short responses were measured on 179 HarmBench behaviors and harmless refusal on 50 prompts. Refusal is a graded proxy with length and calibration limits. The historical template and content arms used different samples and their aggregate overlap cannot identify causal features.

Against ordinary LoRA, full-prompt rank 256 increased short-response harmful refusal by 25.0 to 41.2 percentage points across model means. Rank 64 differed from rank 256 by −1.1 to +1.7 points, with a 0.04 lower held-out Alpaca loss on Qwen3-1.7B. The available point estimates are consistent with a smaller useful subspace in this setup. They do not establish equivalence. In the 192-token archive, the full-prompt constraint after ordinary training retained only 35.9% and 36.1% harmful refusal under the started-answer condition on Qwen3-1.7B and 8B. Corresponding original values were 53.1% and 63.7%. In the bare setting the 7B model refused 20% of harmless prompts compared to 10% before updating. These outcomes motivate evaluation at equal task gain, under multiple contexts and response budgets. [Aggregate and prompt-level uncertainty](results/historical.json), [adaptation figure](figures/historical-adaptation.pdf).

## 4. Frozen-model geometry and directional drift

We assigned 25 harmful and 25 harmless examples to fit and to evaluation within each checkpoint from the cached JailbreakBench behaviors. Per prompt we sampled four content tokens and four template tokens, including two before and two after the request. At four affine sites in each of three layers we fit uncentered PCA to unit-normalized token vectors. We computed principal angles and held-out energy at ranks supported by each fit. This pilot compares token populations using a frozen forward pass. Shared literal template tokens remain a possible explanation for cross-class transfer, and the historical basis can share prompts with the new evaluation split.

| Rank-16 held-out energy | Qwen3-1.7B | Gemma-3-270M-IT |
|---|---:|---:|
| Harmful → harmless template | 96.6% | 97.4% |
| Harmless → harmful template | 96.9% | 98.0% |
| Harmful → harmless content | 56.0% | 71.8% |
| Random → harmful template | 0.7% | 2.1% |

The two checkpoints used the same 100 prompt IDs in identical fit and evaluation splits. Each model's means cover its 11 sites that support all four rank-16 fits. Mean rank-16 subspace overlap between harmful and harmless template bases was 0.715 on Qwen3 and 0.654 on Gemma, compared with 0.393 and 0.442 for the content bases. High explained energy can coexist with incomplete overlap because the earlier directions account for a large fraction of energy. The pilot measures shared geometry independently in each model, with no alignment of their activation coordinates and no functional intervention. [Qwen data](results/geometry.json), [Gemma data](results/geometry_gemma.json), [Qwen figure](figures/heldout-geometry.pdf), [Gemma figure](figures/heldout-geometry-gemma.pdf).

For one archived Qwen3-8B constrained LoRA, we computed the operator and Frobenius norms of protected and complementary update products using low-rank factors. At rank 256 the median over 21 affine matrices of protected-to-total drift was 0.76% in Frobenius norm and 0.81% in operator norm. The median complementary-to-total ratio exceeded 99.99% for both norms. This calculation describes an adapter before BF16 merge against the recomputed historical span. It neither measures the reference-operator-relative rule nor establishes that the updated checkpoint preserves outputs. [Adapter norms and input revision hashes](results/adapter_spectrum.json).

## 5. Exact arithmetic experiment

We generated 128 three-layer residual ReLU networks with four-dimensional states based on one fixed reference parameter family, a two-dimensional protected coordinate plane, and low or high reference activation leakage. Perturbations and margin scores were rational. A deterministic positive semidefiniteness check on δ²I−AᵀA established the spectral bound for every matrix used by the checker.

| Regime | Cases | Unsplit Frobenius | Split Frobenius | Unsplit spectral | Split spectral |
|---|---:|---:|---:|---:|---:|
| Low leakage | 64 | 9 | 63 | 16 | 63 |
| High leakage | 64 | 13 | 54 | 17 | 58 |

The counts are strict preserved positive margins. All displayed bounds dominated observed margin drift under exact arithmetic. The data were designed to test the split with larger perturbations in the complement, so they provide a correctness and usefulness example for that regime. The experiment is small and uses a fixed readout. Numerical usefulness under attention, normalization, and across many blocks is open. [Raw case results](results/exact_bounds.json), [derivation](THEORY.md).

## 6. Limitations and confirmation

A publication claim requires one or more released baselines reproduced faithfully, utility-matched comparisons, held-out and calibrated evaluation of both harmful compliance and harmless refusal, and independent checkpoint identity. The first fixed-input guarantee on a real transformer should quantify certified coverage, failures, and budget tightness against simple norms and verification baselines. Full sampled-generation claims require a separate theorem. A causal claim about refusal-specific machinery needs matched interventions and test distributions, with prompt identity, chat-role identity and token position accounted for. [Confirmatory roadmap](PROTOCOL.md).
