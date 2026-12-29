# Unscaled query updates on two Qwen models

I use Qwen3.5-0.8B and Qwen3.5-2B at the revisions in native_query.py. Both have the same 24-layer schedule and 16 memory heads at layer 22. A matching index need not mean a matching function.

## Training and accuracy

I train only the query rows at layer 22 on the previous SST-2 split. I use the previous rank-four AdamW setting with learning rate 0.006, and a rank-16 comparison at 0.003. The update is exactly the product of the two learned factors, with no gain during training, selection or replay. I evaluate checkpoints at steps 2, 4, 8, 12, 16, 20, 24, 32, 48 and 64. I maximize development accuracy, break ties by lower cross-entropy and take the earlier checkpoint if tied again. I save the factors themselves. I never select a checkpoint on the retrieval task.

For the first comparison I use seeds 9011 through 9018. I report every fit against the frozen model, the ordinary rank-four fit on the same seed and the earlier 0.8B result of 3,029 correct out of 4,608. I retain the original 192 sentiment items and add a second panel of 320 unused SST-2 validation items balanced by label. My strict criterion for an example without a sentiment accuracy loss requires its fit to reach the frozen and same-seed rank-four counts separately on both panels. The 0.8B fit must also meet the historical rate on the original panel. I separately report whether full-vocabulary retrieval accuracy at least matches the frozen model over the entire list panel. These are empirical comparisons. I report paired intervals and do not claim equivalence from a favorable score alone.

## Reversal criterion

The original read is head 12, coordinate 13. I also select 63 other coordinates per model by mean absolute first-order contribution to the target margin on the original 64 discovery prompts without any trained weights. This gives 64 frozen coordinates including the original. I report the original separately and count distinct prompts with at least one event in the wider search. A search over many coordinates changes the opportunity to find an event.

I use 96 new lists with seed 112901, two assignments and three renderings each. An event requires the correct full-vocabulary winner before and after the update and opposite signs of the intact minus ablated target margin with magnitude at least 0.05 logits on each side. I replay candidates near the threshold with merged weights and full passes. I compare substituting the selected term with substituting the rest of the head. I keep prompt, read and seed counts separate. I reserve fresh lists and seeds for a follow-up with the coordinates fixed before that run. An absence of reversals is not a proof of preservation.
