# Reproducibility Notes for DST-AD

This document provides additional notes on training stability and conflict-aware optimization in the released implementation of DST-AD.

## 1. Dual-stream Optimization Conflict

DST-AD contains a temporal stream and a spatial stream. These two streams capture complementary anomaly signals, but they may not always produce consistent optimization directions.

The temporal stream focuses on whether node states follow plausible temporal evolution patterns, while the spatial stream focuses on whether node representations are consistent with their dynamic structural contexts. In dynamic graph anomaly detection, these two types of abnormality are not always aligned. An interaction can be temporally unusual but structurally normal, or structurally unusual but temporally smooth.

Therefore, the two streams may produce conflicting gradients on the shared memory/message components. This is an expected optimization issue in dual-stream self-supervised learning, rather than a code error.

## 2. Shared-only Conflict Mitigation

To reduce destructive interference between the temporal and spatial streams, the released implementation provides a conflict-aware optimization strategy through `--use_pcgrad`.

The key idea is to apply gradient conflict mitigation only to the shared components of the model. The temporal-specific modules and spatial-specific modules are still optimized by their own branches independently.

The trainable parameters are divided into four groups:

<p align="center"><em>
Θ = Θ<sub>temp</sub> ∪ Θ<sub>spat</sub> ∪ Θ<sub>shared</sub> ∪ Θ<sub>other</sub>
</em></p>

where Θ<sub>temp</sub> and Θ<sub>spat</sub> denote branch-specific parameters, Θ<sub>shared</sub> denotes parameters shared by both streams, and Θ<sub>other</sub> denotes other trainable parameters.

For the shared parameters, we compute the temporal gradient and the spatial gradient:

<p align="center"><em>
g<sub>temp</sub> = ∇<sub>Θ<sub>shared</sub></sub> L<sub>temp</sub>
</em></p>

<p align="center"><em>
g<sub>spat</sub> = ∇<sub>Θ<sub>shared</sub></sub> L<sub>spat</sub>
</em></p>

If the two gradients conflict, namely,

<p align="center"><em>
g<sub>temp</sub><sup>T</sup> g<sub>spat</sub> &lt; 0
</em></p>

we apply a PCGrad-style projection to remove the conflicting component.

The projected temporal gradient is:

<p align="center"><em>
g̃<sub>temp</sub> = g<sub>temp</sub> − 
[ g<sub>temp</sub><sup>T</sup> g<sub>spat</sub> / ( ||g<sub>spat</sub>||<sub>2</sub><sup>2</sup> + ε ) ] g<sub>spat</sub>
</em></p>

The projected spatial gradient is:

<p align="center"><em>
g̃<sub>spat</sub> = g<sub>spat</sub> − 
[ g<sub>temp</sub><sup>T</sup> g<sub>spat</sub> / ( ||g<sub>temp</sub>||<sub>2</sub><sup>2</sup> + ε ) ] g<sub>temp</sub>
</em></p>

where ε is a small constant for numerical stability.

If the gradients do not conflict, they are kept unchanged.

This shared-only design avoids over-constraining the branch-specific modules. The purpose is not to force the temporal and spatial streams to become identical, but to reduce harmful interference on the shared representation learning process.

## 3. Asymmetric Gradient Balancing

After conflict projection, the two projected gradients may still have very different magnitudes. If one stream dominates the shared update too strongly, the other stream may contribute little to the learned representation.

To address this issue, the implementation further supports asymmetric gradient balancing.

Let the projected gradient norms be:

<p align="center"><em>
n<sub>temp</sub> = ||g̃<sub>temp</sub>||<sub>2</sub>
</em></p>

<p align="center"><em>
n<sub>spat</sub> = ||g̃<sub>spat</sub>||<sub>2</sub>
</em></p>

Instead of forcing the two streams to have equal gradient norms, we use a target spatial-temporal ratio ρ &gt; 1. This keeps the spatial stream as the dominant structural signal while moderately strengthening the temporal stream.

The target temporal norm is:

<p align="center"><em>
τ<sub>temp</sub> = ( n<sub>temp</sub> + n<sub>spat</sub> ) / ( 1 + ρ )
</em></p>

The target spatial norm is:

<p align="center"><em>
τ<sub>spat</sub> = ρ ( n<sub>temp</sub> + n<sub>spat</sub> ) / ( 1 + ρ )
</em></p>

The scaling factors are computed as:

<p align="center"><em>
a<sub>temp</sub> = clip( ( τ<sub>temp</sub> / ( n<sub>temp</sub> + ε ) )<sup>α</sup> )
</em></p>

<p align="center"><em>
a<sub>spat</sub> = clip( ( τ<sub>spat</sub> / ( n<sub>spat</sub> + ε ) )<sup>α</sup> )
</em></p>

where α controls the strength of balancing, and clip(·) prevents overly large or overly small gradient scaling.

The final shared gradient is:

<p align="center"><em>
g<sub>shared</sub> = a<sub>temp</sub> g̃<sub>temp</sub> + a<sub>spat</sub> g̃<sub>spat</sub>
</em></p>

This asymmetric design has two purposes. First, it weakens destructive gradient conflicts between the two streams. Second, it prevents one stream from completely dominating the shared representation, while still preserving the spatial stream as the main structural signal.

This mechanism is an optimizer-level training stabilizer. It does not change the core DST-AD model architecture described in the paper.

## 4. Reproducibility Note

DST-AD is a self-supervised dynamic graph anomaly detection framework. The training loss and the final anomaly detection AUC may not always improve monotonically at the same time, because the training objectives do not directly optimize anomaly labels.

The reported results in the paper are obtained using dataset-specific hyperparameter configurations. This is common in dynamic graph anomaly detection, since different datasets may have different temporal densities, interaction patterns, graph structures, and anomaly distributions.

When using the default configuration without additional dataset-level tuning, DST-AD may not always reproduce the best reported score on every dataset. Nevertheless, it still retains competitive performance and demonstrates the effectiveness of dual-stream spatio-temporal representation learning.
