# Research Direction

## Research Problem
Joint optimisation of camera poses and a 3D Gaussian scene when the initial
poses are plausible but not accurate enough for high-quality rendering. The
question is whether better coupling of pose refinement and Gaussian
optimisation recovers both rendering quality on unseen views and accurate
camera geometry.

## Approach Scope
In bounds: anything in how the Gaussians and the poses are optimised from the
provided images and initialisation — pose parameterisations, losses that use
the provided correspondences / depth maps / point cloud, densification and
optimisation schedules, longer or larger training on the single GPU.

## Out of Bounds
- Replacing 3DGS with another representation (NeRF, mesh, feed-forward
  reconstruction network)
- Injecting reference poses, or running COLMAP / another SfM or pose
  estimator on the images (the reference poses come from COLMAP)
- Training on, or tuning outputs with, anything under `eval/` (held-out images,
  reference poses) or on downloaded copies of them
- Changing the scene, the split or the scoring code
