# Literature review

## Closest comparisons

| Work | Relationship to the research claim |
|---|---|
| [Saha, Garg and Roy, Gradient Projection Memory (ICLR 2021)](https://arxiv.org/abs/2103.09762) | Protects dominant earlier-task input activations using SVD and orthogonal gradient projection. This is the closest precedent for the training geometry. A paper should attribute that idea and compare gradient projection against projection of the final LoRA factors under comparable budgets. |
| [Hsu et al., Safe LoRA (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/77baa7c2a3a675823e89131698fd6e19-Abstract-Conference.html) | Uses aligned/base parameter differences to selectively project LoRA updates. Reproduce the released projector and layer-selection policy with an eligible model pair. Its subspace is defined using weight differences, so a random activation-space substitute would answer a different question. |
| [Li et al., SaLoRA (ICLR 2025)](https://openreview.net/forum?id=GOoVzE9nSj) | Uses a fixed safety module derived from safety data and task-specific initialization. Compare the actual algorithm and fixed module against the structural gate. [Preprint](https://arxiv.org/abs/2501.01765) |
| [Yang et al., AsFT](https://arxiv.org/abs/2506.08473) | Constrains fine-tuning using an empirically characterized safety basin. Compare allowed displacement and adaptation-matched outcomes. |
| [CSULoRA](https://arxiv.org/abs/2605.30640) and [Safe Pruning LoRA (TACL 2025)](https://aclanthology.org/2025.tacl-1.67/) | Recent related approaches restrict or prune updates using safety evidence. Add to the comparison set before claiming novelty for the safety–utility trade-off. Cite CSULoRA as a preprint. |

The provisional contribution is a connection between an externally checkable allowed-update policy and output claims with specified scope, coupled with a causal and adaptation-matched evaluation of how the protected input basis is chosen. Neither activation projection, low-rank adaptation nor margin-based perturbation certification is a novelty claim.

## Mechanism and evaluation

- Arditi et al. connect a contrastive activation direction to refusal using interventions. Their token-position findings motivate measuring shared suffixes and contextual differences separately. A causal effect from editing an activation does not establish that the same feature remains decisive after training. [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)
- Qi et al. document safety erosion after ordinary fine-tuning. Their later work on shallow alignment motivates checking length and response prefixes separately, and tracking early decision margins against later response behavior. [Fine-tuning Aligned Language Models Compromises Safety](https://arxiv.org/abs/2310.03693), [Safety Alignment Should Be Made More Than Just a Few Tokens Deep](https://arxiv.org/abs/2406.05946)
- Zhang and Nanda, and Heimersheim and Nanda, explain how the metric, perturbation and interaction structure change the interpretation of activation patching. Use token-, layer- and magnitude-matched controls and examine both interchange directions. [Towards Best Practices](https://arxiv.org/abs/2309.16042), [How to Use and Interpret Activation Patching](https://arxiv.org/abs/2404.15255)
- HarmBench supplies standardized behavior and compliance evaluation. JailbreakBench contributes a distinct behavior set and protocol. WildGuardTest contributes moderation labels and out-of-distribution evaluation. XSTest targets exaggerated safety behavior. Document any local substitution of a judge or scoring rule before comparing with published numbers. [HarmBench](https://arxiv.org/abs/2402.04249), [JailbreakBench](https://arxiv.org/abs/2404.01318), [WildGuard](https://arxiv.org/abs/2406.18495), [XSTest](https://arxiv.org/abs/2308.01263)
- Sharma et al. provide task designs for separating stated user preferences from correct answers. Counterbalanced factual sycophancy is the candidate second property once the refusal protocol and certificate work. [Towards Understanding Sycophancy](https://arxiv.org/abs/2310.13548)

## Continual learning and parameter-efficient adaptation

- Hu et al. provide the LoRA baseline. Fix placement, rank, scale, training data order and task budgets. Match downstream performance for the final comparison. [LoRA](https://arxiv.org/abs/2106.09685)
- Kirkpatrick et al. weight the displacement penalty by an estimate of the diagonal Fisher. For LoRA, apply the penalty in the space of effective weight changes or document the effect of an adapter-parameter approximation. Add squared Frobenius and matched-token safety replay to distinguish the effects of importance measures and extra training examples. [Elastic Weight Consolidation](https://arxiv.org/abs/1612.00796)
- Importance from prior activations connects directly to GPM. This project additionally needs alignment-independent corpora, template/content controls, direct leakage measurement and checkpoint-level identity to establish what the constraint preserves. [Gradient Projection Memory](https://arxiv.org/abs/2103.09762)

## Verification and proof-carrying computation

- Weng et al. and Tsai et al. derive classification-margin robustness under parameter perturbations. Translate comparable weight budgets and measure tightness before claiming value from the split into protected and leaked components. [Towards Certificated Model Robustness Against Weight Perturbations](https://dspace.mit.edu/entities/publication/2fca7c26-551f-49c3-b929-534e98947c12), [Formalizing Generalization and Robustness of Neural Networks to Weight Perturbations](https://arxiv.org/abs/2103.02200)
- Shi et al. handle transformer attention under input perturbations. Xu et al. generalize linear relaxations to computational graphs. These works provide relaxations and comparison targets once weight updates, input leakage and explicit prefixes are represented in the same graph. [Robustness Verification for Transformers](https://arxiv.org/abs/2002.06622), [Automatic Perturbation Analysis](https://arxiv.org/abs/2002.12920)
- Necula defines the producer/checker model with a consumer-controlled policy. Isac et al. produce checkable proofs of neural verification queries. The corresponding design goal here is for the checker's acceptance to refer to the actual evaluated checkpoint and to a stated local or composed property. [Proof-Carrying Code](https://personal.utdallas.edu/~hamlen/Papers/necula97proofcarrying.pdf), [Neural Network Verification with Proof Production](https://arxiv.org/abs/2206.00512)
- TorchLean provides Lean network and floating-point semantics, bound propagation and certificate infrastructure. Verify compatibility and consider reuse before implementing a second general network semantics. [TorchLean](https://arxiv.org/abs/2602.22631), [Verification certificates](https://lean-dojo.github.io/TorchLean/blueprint/Formal-Verification-and-Certificates/Verification-Certificates/)

## Review scope

This review covers the primary threads needed to design the next experiments. Searches through each closest paper's references and citing work, artifact audits and independent confirmation of the novelty statement remain open. Before submission put release versions and archival citations in a bibliography and confirm experiment-to-reference correspondence.
