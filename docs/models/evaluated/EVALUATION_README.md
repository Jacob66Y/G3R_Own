# Evaluation commands and inputs

The maintained protocol is `input_visible_scene_rigid_v3`: one rigid scene ICP shared by room and objects, visibility from the actual selected input cameras on both GT and prediction, and full-scene occlusion context for object image metrics. Evaluation consumes meshes, independent GT instances, camera calibration and explicit mappings. It does not run inference.

Start with `configs/evaluation/scene.example.json`. Replace the scene, GT objects/boxes and **all example camera values** with the actual selected input calibration; do not evaluate using the illustrative identity camera. Configure local GT/prediction mesh paths and a fresh output root. Copy the completed config into `local_only/` and set `paths.evaluation_config` to that file.

```bash
g3r evaluate --config configs/evaluation/visible.json --paths local_only/paths.local.yaml --dry-run
g3r evaluate --config configs/evaluation/visible.json --paths local_only/paths.local.yaml
g3r evaluate --backend-help
```

Backend positional commands can also be forwarded after the explicit `default` workflow:

```bash
g3r evaluate default validate-visible local_only/evaluation.json --paths local_only/paths.local.yaml
```

The `from-genrecon` adapter derives input camera IDs and prediction mesh mappings from the consolidated inference schema. Supply independently annotated GT and target packs for datasets that need them; inspect backend help for `--targets`, `--structure` and object mappings. Configuration JSON supports `${paths.name}` through the same local settings as the other commands.

Room and `object_scene` compare complete predicted/GT scene surfaces. Object crops use the same GT OBB at 1.1 times its full side lengths, preserving translation and rotation; crossing triangles are clipped without cap faces. `object_mesh` compares explicitly mapped separate object meshes in 3D only. Include every GT object; an empty mapping denotes a missing prediction. The legacy `object` scope and structural exclusion mask are rejected.

The fixed geometry metrics use 200,000 independent area samples, unsquared symmetric Chamfer distance in metres, precision/recall at 10 cm and normal consistency with a 20 cm distance cap. The reported paper arithmetic mean of precision/recall and harmonic F1 remain distinct. Missing surfaces receive the original zero completeness/F scores and explicit undefined/infinite Chamfer status; aggregation does not drop them.

Visibility uses the source tolerances, camera frusta and first full-GT surface. Scene ICP is rigid; there is no per-object alignment or scale fitting. Input-visible evaluation renders GT visibility and therefore requires the compatible rendering GPU environment even with `evaluate_2d:false`. Legacy geometry-only evaluation without visibility can run on CPU when explicitly selected with its own new config/output.

For image metrics, provide independent held-out evaluation cameras and set `evaluate_2d:true`. Supply `weights.alexnet`/`weights.clip`, or local `eval_alexnet`/`eval_clip` paths, for enabled perceptual metrics. LPIPS/CLIP compare depth and normal renderings; these are not RGB texture metrics. Weights remain external and there is no random-weight fallback. See [the metric specification](EVALUATION_PROTOCOL.md) and the numerical implementation in `src/g3r/evaluation/protocol/` for formulas, masks, sampling, crop and empty-result behavior.

Fresh tests cover geometry, visibility, ICP, metric thresholds and missing/empty results. A complete production evaluation with real assets and rendering has not been rerun during consolidation. Original study commands and reports remain in the local historical archive, outside this maintained command surface.
