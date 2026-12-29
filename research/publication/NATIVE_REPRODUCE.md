# Replaying the unscaled query studies

I used Transformers 5.3.0, PyTorch 2.6.0 with CUDA 12.4, NumPy below 2.3, pyarrow 22.0.0, pandas 2.3.3, requests and sentencepiece on one A10G per job. The model revisions are in [native_query.py](native_query.py), and [mechanism_train.py](mechanism_train.py) pins the SST-2 files. The studies use the text backbone in binary32 with TF32 disabled. The [job records](results/native_runs.json) include the completed runs and their application times.

## Local verification

Run these commands in the publication directory with Python assertions enabled. The CPU analysis requires NumPy. It uses no model service. The test command also requires pytest.

```text
python validate_native.py
python -m pytest -q -p no:cacheprovider test_native.py test_native_replay.py
```

The validator works in a temporary directory. It checks the recorded digests, regenerates the estimates and compares them with the published values. The uncompressed records fit the structure used by [mech_records.py](mech_records.py). To inspect one run interactively in Python, use the following.

```python
from native_analysis import load
run = load("native_again_large")
print(run["meta"])
print(run["fits"][0]["choice"])
```

The list in each choice contains the step, development count, cross-entropy and factor digest. Each weights field is base64 of the two C-order little-endian binary32 factors concatenated in input then output order. The input shape is rank by model width and the output shape is 2,048 by rank. There is no separate gain. A SHA-256 comparison ties these bytes to the selected training checkpoint, and a Gram product checks the effective norm independently. Frozen and updated prompt rows contain the winner ID, gap to the runner-up, intact target margin and the ablated margin for each read in the declared order. The separate replays contain the prompt and coordinate indices, then the base, updated, selected-term substitution and remaining-head substitution measurements.

## GPU reruns

Start from a separate checkout to preserve the archived inputs. The commands below save structured output to UTF-8 logs. Run both initial analyses before the repetitions. Replaying training on other hardware may change checkpoint digests and should be reported separately.

```text
python native_small.py > small.log
python native_large.py > large.log
python native_analysis.py small.log large.log
python native_again_small.py > again_small.log
python native_again_large.py > again_large.log
python native_analysis.py again_small.log again_large.log
python native_single.py
python native_pooled.py
python native_control_small.py > control_small.log
python native_control_large.py > control_large.log
python native_control_analysis.py control_small.log control_large.log
python native_manifest.py small
python native_manifest.py large
python native_cert_small.py > cert_small.log
python native_cert_large.py > cert_large.log
python native_endpoint_check.py cert_small.log cert_large.log
python native_final_small.py > final_small.log
python native_final_large.py > final_large.log
python native_final_analysis.py final_small.log final_large.log
python native_witness.py small
python native_witness.py large
python native_witness_small.py > witness_small.log
python native_endpoint_check.py witness_small.log
python native_wide_small.py > wide_small.log
python native_wide_large.py > wide_large.log
python native_wide_analysis.py wide_small.log wide_large.log
python native_effects.py
python native_strict.py small
python native_strict.py large
python native_strict_small.py > strict_small.log
python native_strict_large.py > strict_large.log
python native_endpoint_check.py strict_small.log strict_large.log
python native_opportunity_large.py > opportunity_large.log
python native_opportunity_analysis.py opportunity_large.log
python native_extra.py
python native_extra_large.py > extra_large.log
python native_endpoint_check.py extra_large.log
```

The analysis commands recover chunked logs, check message digests and save compressed evidence. The manifest commands regenerate the short witness jobs. I select up to four examples per fit passing both the sentiment and retrieval criteria, reserving the strongest example from the single selected read when present. I order the remaining cases by the smaller absolute effect across the two endpoints. The manifest does not depend on the later step-32 comparison.

The final fixed-read experiment has a separate witness manifest. Only the smaller model produced qualifying events on its primary read, so there is no corresponding 2B witness job. The two strict manifests cover every qualifying event over the original 64 reads in the first, second and last panels. These sets overlap the earlier witnesses. The additional 2B manifest covers all qualifying cases across its four new sets of lists. Count each fit, prompt and coordinate once.

The separate 2B opportunity experiment keeps the previous factors by reproducing the same training trajectory and checking the digest of the selected weights and the full development history. It adds four groups of 96 lists. Every prompt with a correct frozen answer and a frozen effect of magnitude at least 0.048 is replayed, even if the updated answer is wrong. The denominator includes only those with at least 0.05 confirmed in the frozen model. The analysis also checks that these prompts are absent from the earlier three panels.

To regenerate the figure, install Matplotlib and run `python native_figure.py` from the publication directory. It recovers all points from the archived screens, replaces the reversal coordinates with the full replay measurements and checks that the highlighted sets match. I used Matplotlib 3.10.8 for the PDF and PNG.

## Numerical and exact checks

The final-token calculation reuses earlier keys and values of the last attention layer. The unchanged path is evaluated both ways. Every candidate at or above 0.048 logits on both sides is replayed by a full forward pass with the learned product merged into the query rows. The reported threshold is 0.05. I also replay three predetermined controls per fit. The second and third panels recompute the term using sequential memory updates and compare full-vocabulary logits. These checks apply to the candidates that passed the numerical screen. They do not establish that the screen found every reversal.

At the selected endpoints the convolution inputs, query rows, residuals and effective readout are lifted to a dyadic grid with denominator $2^{80}$. The verifier checks the preactivation sign for the factor product and the actual merged row. It brackets the signed output margins by integer square roots, subtracts the intervals and requires strict separation beyond 0.05 in opposite directions.

For the winner, I absorb the RMS gain into the residual and omit its common positive divisor. I multiply the vocabulary matrix and residual by separate powers of two and round to integers. Let $d$ be the width and $H,Y$ the largest absolute rounded entries. When $d H Y$ is at most $2^{53}$ every product and partial sum is representable in binary64. With rounding errors of at most one half per entry, the error in one scaled dot product is at most $d((H+Y)/2+1/4)$. I require the difference between the two highest integer scores to exceed twice that bound.

The integer checks start from the captured statistics. They trust the producer to capture the correct tensors, reduce the dot products and scan all rows. They apply to the stated endpoints. There is no guarantee for intermediate weights, another prompt or an entire generated response.
