# Experiment Overview

## mipnerf360_bicycle_core
Tests the benchmark’s core question on a concrete real scene: starting from
imperfect poses, a method should improve both held-out rendering quality and
recovered camera geometry relative to a matched baseline run on the same data.

## ablation_components
Tests whether the improvement is attributable to a coherent stack of modeling
and optimization choices rather than a single uncontrolled change. A strong
result should show a meaningful progression from the plain baseline through the
intermediate variants to the full system under the same scene and evaluation
protocol.
