# Fixed reads on an additional training panel

I designed this replication after the step-32 comparison. That comparison left no fully qualifying reversal on the smaller model and one qualifying fit with reversals on the larger model's second panel. I use 16 additional rank-four training seeds, 9211 through 9226, with the same optimizer, 128 training reviews and development rule. I evaluate 96 new lists with seed 482319. The 192, 320 and 128 sentiment examples are reused. I keep all fits.

The primary read on 0.8B is head 12 coordinate 12. On 2B it is head 12 coordinate 8. These follow the single-read selection rule from the first panel. I include the original coordinate 13 and the other model's primary coordinate separately. I use the same thresholds, two assignments and three renderings. The main result is the number of fits with at least one primary reversal under all of these conditions.

* All three sentiment counts match or exceed the frozen and actual step-32 counts on their respective panels.
* The small model meets the earlier 3,029 in 4,608 sentiment rate on the original panel.
* The fit matches or improves frozen retrieval accuracy on all 576 prompts taken together.
* The selected checkpoint differs from step 32, so the comparison can detect a loss.
* Both full-model replays support the reversal with the correct vocabulary winner.

I report the counts before applying these conditions, the individual comparisons and the outcomes for the two secondary reads. This is the last seed panel for this comparison. The existence of a qualifying update does not imply an advantage in expectation.
