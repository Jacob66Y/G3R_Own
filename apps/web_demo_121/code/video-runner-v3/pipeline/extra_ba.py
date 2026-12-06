"""Extra refinement and track diagnostics for the uploaded video."""
import json
from pathlib import Path

import numpy as np
import torch


def install(output):
    from glob3r.optimization.reconstruction import ReconstructionOptimizer, config

    original = ReconstructionOptimizer.bundle_adjustment
    defaults = dict(config.BUNDLE_ADJUSTER_OPTIONS)
    options = dict(defaults)
    options["max_num_iterations"] = max(80, defaults["max_num_iterations"] * 2)
    options["function_tolerance"] = defaults["function_tolerance"] * 0.25

    def summary(optimizer):
        active, frozen, _ = optimizer._build_ba_observation_mask()
        cameras = torch.bincount(optimizer.camera_indices.detach().cpu().long()[active], minlength=optimizer.N)
        points = optimizer.points_indices.detach().cpu().long()[active].unique()
        return {"observations": int(active.sum()), "tracks": len(points),
                "frozen_cameras": frozen.tolist(), "observations_per_camera": cameras.tolist()}

    def residuals(optimizer, record):
        loss = optimizer.reproj_loss.detach().cpu().numpy()
        error = np.linalg.norm(loss, axis=1)
        if len(error):
            if not np.isfinite(error).all():
                raise ValueError("Nonfinite GloB3R reprojection errors")
            record["reprojection_px"] = {
                "median": float(np.median(error)), "p90": float(np.percentile(error, 90)),
                "rmse": float(np.sqrt(np.mean(error ** 2))),
            }

    def refine(optimizer, return_reproj_res=False, **kwargs):
        result = original(optimizer, return_reproj_res=return_reproj_res,
                          BUNDLE_ADJUSTER_OPTIONS=options, **kwargs)
        if not return_reproj_res or not result:
            return result

        initial = summary(optimizer)
        residuals(optimizer, initial)
        records = [dict(stage="original_final_pass", **initial)]
        for threshold in (0.006, 0.004):
            saved_rays = list(optimizer.invalid_ray)
            saved_points = list(optimizer.invalid_points)
            optimizer.filter_tracks_by_reprojection(max_reprojection_error=threshold)
            candidate = summary(optimizer)
            # Keep cameras supported if a stricter threshold disconnects any
            # previously constrained camera or removes too much of the graph.
            frozen_before = set(records[-1]["frozen_cameras"])
            camera_support_lost = set(candidate["frozen_cameras"]) - frozen_before
            enough_tracks = candidate["observations"] >= 0.8 * records[-1]["observations"]
            if camera_support_lost or not enough_tracks:
                optimizer.invalid_ray = saved_rays
                optimizer.invalid_points = saved_points
                print(f"EXTRA_BA keeping tracks at candidate threshold={threshold}", flush=True)
            print(f"EXTRA_BA start threshold={threshold} prune_accepted={not camera_support_lost and enough_tracks}", flush=True)
            result = original(optimizer, return_reproj_res=True, BUNDLE_ADJUSTER_OPTIONS=options, **kwargs)
            if not result:
                raise RuntimeError("Extra BA could not optimize the remaining observations")
            record = dict(stage="extra_pass", threshold_normalized=threshold,
                          prune_accepted=not camera_support_lost and enough_tracks, **summary(optimizer))
            residuals(optimizer, record)
            records.append(record)
            print(f"EXTRA_BA end {record['observations']} observations {record.get('reprojection_px')}", flush=True)

        report = {"solver_options": {key: options[key] for key in ("max_num_iterations", "function_tolerance")},
                  "default_solver_options": {key: defaults[key] for key in ("max_num_iterations", "function_tolerance")},
                  "stages": records}
        path = Path(output) / "ba-quality.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return result

    ReconstructionOptimizer.bundle_adjustment = refine
