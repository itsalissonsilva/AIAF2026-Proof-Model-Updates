# Certifying which way the query reads the memory

I added this exploratory check while the main jobs were running, before seeing the query results. I use the same five fits and the same selected coordinate. The fixed traces for the final MLP no longer apply when a query changes, but I can still certify the sign of the contribution to the raw read at the site of the edit.

Let $x_j$ be the rows entering the query projection in the last causal convolution window, in order, and let $k_j$ be the convolution filter for the selected channel $c$. The input to SiLU is

$$
z=(w_c+m_c)^\top v,\qquad v=\sum_j k_j x_j .
$$

The projection and convolution have no biases. SiLU preserves the sign of its input, and both the query normalization and the head scale are positive. Since the memory depends only on the keys, values, decay and write gates, an update confined to the query leaves the memory fixed. Thus the sign determines the orientation of this contribution for a nonzero memory row. Its length and its effect on the answer may still change.

For the fitted row $m_c$, sign preservation throughout the segment from zero to that row is equivalent to strict agreement at both endpoints because the preactivation is affine. I also test every row in the learned input space of norm at most $\|m_c\|$. Other query rows may vary arbitrarily. In that family the sign stays fixed exactly when

$$
|w_c^\top v|^2 > \|m_c\|^2\|Pv\|^2,
$$

where $P$ projects onto the row space of the learned input factor $A$. An update opposite the signed projected input reaches equality at the boundary. I compare this test to allowing all input directions at the same row budget and to using the entire fitted matrix norm as the row budget within the learned space. The family changes between these comparisons.

I compute the base score, input norm, Gram matrix, factor products and row norms as integers after lifting the captured binary32 values to a dyadic grid. The saved sufficient statistics allow the comparisons to be recomputed without the model. The capture and reduction to these statistics remain trusted. I check the adapter digests, the two endpoint signs and the observed effects against the independent query run. I count cases where the sign is certified yet the effect of removing the read reverses while the correct token remains the winner. Such a case would distinguish a local invariant from a downstream causal effect.
