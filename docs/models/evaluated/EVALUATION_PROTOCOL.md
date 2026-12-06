# Appendix B implementation decisions

Paper source: `/mnt/aoss/GenRecon.pdf`, printed pages 15–16.

## Explicit paper requirements

- Held-out posed test views; depth/normal mesh rendering.
- ScanNet++ 876×584; 3D-FRONT 512×512.
- Per-pixel errors on valid GT **intersection** valid prediction. Completeness
  separately penalizes missing predictions. Additional GT validity masks exclude
  unobserved/undefined regions, windows and mirrors where annotations are supplied.
- Pool frame-pixel pairs: MAE = mean |p−g|; RMSE = sqrt(mean (p−g)²);
  AbsRel = mean |p−g|/g; SqRel = mean (p−g)²/g; normal error = mean acos(n·n*) degrees.
  SqRel has metre units; AbsRel is dimensionless. Do not average per-frame RMSEs.
- LPIPS (AlexNet) and CLIP image-embedding cosine similarity on **both depth and
  normal images**, GT masking, mean over test views. Not RGB texture metrics.
- Uniform area sampling of 200k points on each mesh; symmetric nearest neighbours.
  CD = 0.5 × (mean pred→GT distance + mean GT→pred distance), unsquared metres.
- Precision and recall at 0.1 m. Appendix B calls their “mean” F-score. We preserve
  that literal arithmetic definition and also output harmonic F1, named distinctly.
  This ambiguity cannot be resolved from the supplied paper alone.
- Normal consistency = symmetric average absolute dot product at matched sampled
  surface points; pairs farther than 0.2 m contribute zero (not dropped).
- Clip predicted geometry before sampling to an observation envelope: ScanNet++
  full-scanner 1.1 cm fusion voxels dilated 15 cm; 3D-FRONT GT AABB inflated 20%.

## Choices not fully specified by the paper

These are frozen, recorded choices, **not a claim of bit-exact author evaluation**:

- CLIP backbone: OpenAI ViT-B/32; LPIPS package v0.1 with pretrained AlexNet.
- Depth perceptual encoding: shared [0,10] m linear grayscale repeated in RGB,
  clipped to [0,1], rounded to 8-bit. The range is configurable but identical for
  all methods/GT. No separate per-image or per-method min/max normalization.
- Normal image: geometric camera-space unit face normal, flipped toward camera,
  mapped from [-1,1] to [0,1], rounded to 8-bit RGB. Background black. Direct
  angular errors use float normals, not quantized PNGs. Unsigned 3D normals remain
  face normals regardless of winding.
- Render backend: nvdiffrast CUDA, no antialiasing on metric depth/normals; near
  0.01 m and far 100 m; no backface culling. Fully invalid GT views are logged but
  excluded from perceptual averages; valid views with missing predictions remain.
- Completeness is the pooled valid-intersection count divided by valid-GT count.
- Uniform samples use triangle face normals and deterministic independent random
  streams. Identical meshes therefore have small nonzero Monte Carlo CD; this is
  expected for nearest neighbours between independent sample sets. Methods share
  random seeds and the same GT samples; no per-method sampling advantage.
- F-score threshold uses ≤0.1 m; normal cap uses ≤0.2 m.
- AABB inflation scales each full side by 1.2 about its centre. Voxel dilation uses
  Euclidean distance between voxel centres; occupied-cell surface clipping is exact
  to that discrete envelope. No nearest-point post-sampling rejection approximation.
- SAGE uses 512² and the synthetic AABB envelope; SCCREAM may explicitly use that
  envelope too. These dataset extensions are not defined in Appendix B.
- `object_scene`: crop **both complete predicted and complete GT scenes** to the
  same 1.1× GT object OBB. Retain all walls, floor, ceiling, objects and neighbours;
  no structural exclusion. Exact crossing-triangle clipping adds no caps. Compute
  3D plus enabled 2D metrics on those two cropped surfaces.
- `object_mesh`: explicitly map each GT instance to its separately generated object
  mesh and compare the complete meshes. No bbox crop, structural masking, ICP or
  scale fitting. **3D metrics only**, even when global 2D evaluation is enabled.
  All GT IDs must have a mapping; [] means missing, unknown/missing keys are errors.
- Both are user-defined extensions. Their scores remain separate. The old `object`
  scope/structural-mask protocol is rejected rather than silently reinterpreted;
  archived scores retain the original meaning.
- Scene-crop image metrics retain the same camera framing without object zoom.
  Outside-crop occluders are absent on both sides. Small regions can occupy few
  pixels, so read LPIPS/CLIP with pixel counts, completeness and 3D scores.
- Empty prediction CD is infinite, represented as null plus status for strict JSON.
  Undefined intersection depth errors are not interpreted as perfect reconstruction.

The paper mentions FID/KID in its masking paragraph but does not define or report
them in its metric formulas. They are not included in this requested fixed pipeline.
RGB LPIPS/CLIP and material/texture fidelity require a separate lighting-matched
appearance protocol; the paper's depth/normal metrics cannot evaluate texture alone.
