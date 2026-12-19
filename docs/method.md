# Conditional Object-Region Attention

In a pick-and-place scene, an action query can assign substantial attention to the
image and still miss the object. CORA learns to move part of that attention from
irrelevant patches to the object. The policy retains control over how much attention
to allocate to images.

<picture>
  <source media="(max-width: 620px)" srcset="../assets/overview-mobile.png">
  <img src="../assets/overview.png" width="100%" alt="CORA adapts action queries in 24 low-frequency RoPE pairs. In a two-mug task with π₀.₅, the target attention ratio across both cameras rises from 8.88% to 18.87%.">
</picture>

## 1. Adapt the action query

For each selected layer and head, a bias-free projection maps the action hidden
state to a vector $v=xW$ of length 48. In the selected rotary band $B$ the residual is

$$
\Delta q_B=0.25\,\operatorname{stopgrad}(\lVert q_B\rVert_2)
\frac{v}{\sqrt{1+\lVert v\rVert_2^2}}.
$$

[The adapter](../src/afterimage/adapter.py) rotates this residual with
the original full-head frequencies. For a 256-dimensional head, the 24 rotary
pairs occupy indices 104–127 and 232–255 in split-half layout. The dot product
with each rotated image key, scaled by $1/\sqrt{256}$, gives the logit increment
$d_i$. Zero initialization reproduces the original attention at initialization.

The [paper configurations](../configs/_libero.py) use layers
15–17 and heads 0–1 (zero-based). Six matrices of shape 1024 × 48 add 294,912
parameters. The internal parameter name `low24_kernel` preserves checkpoint compatibility.

## 2. Preserve visual attention

Let $I$ contain the valid image keys for a single action query and head. For
original logits $z$, [the correction](../src/afterimage/attention.py) is

$$
c=\log\sum_{i\in I} e^{z_i+d_i}-\log\sum_{i\in I}e^{z_i},
\qquad z'_i=z_i+d_i-c\quad (i\in I).
$$

Other logits stay fixed. The sum of exponentials over image keys is conserved,
so the shared softmax preserves both total image attention and each non-image
probability. This is a local guarantee for the same inputs. Earlier updates can
change the hidden states that later layers receive.

## 3. Supervise the region

For a patch occupancy $m_i$ and updated shared-softmax probabilities $P'$,
pool the selected heads before taking the ratio

$$
r=\frac{\sum_h\sum_{i\in I}P'_{hi}m_i}{\sum_h\sum_{i\in I}P'_{hi}}.
$$

The [routing loss](../src/afterimage/losses.py) averages $-\log r$ over the selected layers, the first five
action queries, and samples with visible targets. All samples contribute to
flow matching. The [policy loss](../src/openpi/models/pi0.py) is
$L_{\mathrm{flow}}+0.05L_{\mathrm{route}}$.

[The attention integration](../src/afterimage/integration.py) recomputes the routing branch
with detached hidden states, queries, keys, and original logits. Its gradients
reach only the current layer's adapter. The flow loss trains the adapter and the
usual trainable policy parameters. Sampling omits the region targets and auxiliary
branch and reuses the standard key/value cache.

## 4. Reading the attention maps

The [Attention Explorer](https://cyanhaze.github.io/projects/AfterImage/#attention) shows paired
initial observations. Both examples show front-camera attention maps. The percentages measure the share
of visual attention on target patches across **both cameras**, averaged over the ten denoising
steps for the first action chunk.

![Front camera, Stock and CORA attention, and their signed difference for a π₀ microwave task](../assets/attention.png)

For this π₀ example, the target attention ratio rises from 8.53% to 18.81%. The
overview above shows a π₀.₅ example in which the robot must
place two mugs on separate plates. Its ratio rises from 8.88% to 18.87%. We selected these
examples for increased target attention. Task success is measured separately in
[closed-loop evaluation](https://cyanhaze.github.io/projects/AfterImage/#results).
