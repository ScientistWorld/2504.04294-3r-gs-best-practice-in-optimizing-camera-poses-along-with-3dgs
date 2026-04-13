# Research Direction

## Research Problem
The benchmark studies joint optimization of camera poses and 3D Gaussian scene
parameters when the initial poses are plausible but not accurate enough for
high-quality rendering. The scientific question is whether better coupling of
pose refinement and Gaussian optimization can recover both rendering quality
and accurate camera geometry.

## Approach Scope
In-bounds work includes improvements to joint optimization of Gaussians and
poses, alternative parameterizations or optimization schedules within the same
problem family, stronger use of the provided image evidence, and other changes
that keep the central task intact. The central object of study should remain a
3D Gaussian Splatting system that learns from the same images and imperfect
initial poses.

## Out of Bounds
- Replacing 3DGS with a different scene representation such as NeRF, mesh
  fitting, point-based SLAM, or a feed-forward reconstruction network
- Solving the task by injecting ground-truth poses or a separate stronger pose
  system at evaluation time
- Changing the benchmark into a different dataset, scene, or split and calling
  that an improvement on `mipnerf360_bicycle_core`
