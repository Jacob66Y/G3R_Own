"""Run ordered GloB3R and persist final RGBD directly from optimizer state."""
import argparse
from pathlib import Path

import numpy as np

from export_glob3r_rgbd import dense_valid_mask, numpy, persist_sources, ply_count
from metric_scale import MetricDepthSamples, write_estimate


def source_from_optimizer(optimizer, images, input_paths, save_path):
    selected = [int(index) for index in optimizer.selected_idx]
    n, channels, height, width = images.shape
    if len(input_paths) != n or channels != 3:
        raise ValueError('Prediction/image order mismatch')
    for field in ['point_clouds_local_refine','point_clouds_global_refine']:
        if not hasattr(optimizer,field):
            raise ValueError(f'{field} missing: final dense export must run before RGBD persistence')
    pose = np.zeros((n,4,4),dtype=np.float64)
    pose[:,:3] = np.loadtxt(Path(save_path)/'poses_final.txt').reshape(n,3,4)
    pose[:,3,3] = 1
    original_k = numpy(optimizer.intrinsics).astype(np.float64,copy=False)
    radial = numpy(optimizer.distortion_coefficients).reshape(n).astype(np.float64,copy=False)
    scaling = np.diag([1/float(optimizer.scale_w),1/float(optimizer.scale_h),1.0])
    stems = [Path(path).stem for path in input_paths]
    ids = [int(stem) for stem in stems] if all(stem.isdecimal() for stem in stems) else [Path(path).name for path in input_paths]
    if len(set(ids)) != len(ids):
        ids = [Path(path).name for path in input_paths]
    assert len(set(ids)) == len(ids)
    assert np.isfinite(pose).all() and np.isfinite(original_k).all() and np.isfinite(radial).all()
    return {
        'selected':selected,'images':images,'poses':pose,
        'intrinsics':scaling[None]@original_k,'original_intrinsics':original_k,'k1':radial,
        'local_final':optimizer.point_clouds_local_refine,
        'world_final':optimizer.point_clouds_global_refine,
        'base_local':optimizer.point_clouds_local,'confidence':optimizer.point_conf,
        'source_files':{'input_images':[str(path) for path in input_paths],
                        'final_pose':str(Path(save_path)/'poses_final.txt'),
                        'final_intrinsics':str(Path(save_path)/'intrinsics.txt'),
                        'final_distortion':str(Path(save_path)/'distortions.txt')},
        'height':height,'width':width,
        'original_wh':[float(optimizer.scale_w)*width,float(optimizer.scale_h)*height],
        'source_frame_ids':ids,'scene':Path(input_paths[0]).parent.name,
        'expected_dense_count':ply_count(Path(save_path)/'points_dense.ply'),
        'provenance':'Captured directly from final optimizer state after completed BA and dense export; no mmap file-number lookup.',
        'preprocessing':'Uses the exact GloB3R network RGB grid and its own scale_w/scale_h camera convention; no extra coordinate offset.',
    }


def install_final_rgbd_hook(output, input_paths, optimizer_class=None, metric_samples=None,
                            ba='standard', depth_refine=True):
    if optimizer_class is None:
        from glob3r.optimization.reconstruction import ReconstructionOptimizer
        optimizer_class = ReconstructionOptimizer
    original = optimizer_class.refine_reconstruction

    def refine_and_persist(self, *args, **kwargs):
        result = original(self,*args,**kwargs)
        save_path = args[0] if args else kwargs['save_path']
        images = kwargs.get('imgs')
        if images is None:
            raise ValueError('RGBD hook requires refine_reconstruction(imgs=...)')
        source = source_from_optimizer(self,images,input_paths,save_path)
        source['provenance'] = f'Exported from GloB3R optimizer state (BA: {ba}, depth refinement: {depth_refine}).'
        manifest = persist_sources(source,output)
        if metric_samples is not None:
            def final_sampler(ordinal, frame, rows, cols):
                reference = metric_samples.frames[frame]
                if (reference['height'], reference['width']) != (source['height'], source['width']):
                    raise ValueError('Original metric and final depth use different pixel grids')
                _, valid = dense_valid_mask(source, ordinal, frame)
                confidence = numpy(source['confidence'][frame]).squeeze()
                valid_samples = valid[rows, cols] & (confidence[rows, cols] >= metric_samples.confidence_threshold)
                return source['local_final'][ordinal, rows, cols, 2], valid_samples

            estimate = metric_samples.estimate(source['selected'], final_sampler)
            metric_samples.save(Path(output) / 'metric-scale-reference.npz')
            write_estimate(manifest, output, estimate)
            print(f'MODEL_METRIC_SCALE {estimate["status"]} '
                  f'scale={estimate["scale_native_to_model_metric"]} '
                  f'frames={estimate["frames_used"]}/{estimate["frames_considered"]}', flush=True)
        print(f'FINAL_RGBD_MANIFEST {Path(output)/"manifest.json"}',flush=True)
        return result

    optimizer_class.refine_reconstruction = refine_and_persist
    return original


def install_metric_reference_hook(input_paths):
    from glob3r.inference import ordered
    original = ordered.run_window_inference
    samples = MetricDepthSamples()

    def capture_raw_windows(*args, **kwargs):
        result = original(*args, **kwargs)
        options = args[2] if len(args) > 2 else kwargs['args']
        samples.capture_windows(result, options.window_size, input_paths)
        print(f'MODEL_METRIC_REFERENCE frames={len(samples.frames)} '
              f'max_samples_per_frame={samples.max_samples}', flush=True)
        return result

    ordered.run_window_inference = capture_raw_windows
    return samples


def install_geometry_options(ba, loop_closure, depth_refine, output):
    import torch
    from glob3r.inference import ordered
    from glob3r.optimization.reconstruction import ReconstructionOptimizer

    if not loop_closure:
        class NoLoopDetector:
            loop_closures = ()

            def extract_descriptors_img(self, _images):
                pass

            def find_loop_closures(self):
                pass

        ordered.load_loop_detector = lambda *_args, **_kwargs: NoLoopDetector()

    if ba == 'off':
        def export_sparse_observations(self, return_reproj_res=False, **_kwargs):
            if not return_reproj_res or not depth_refine:
                return
            active, _, _ = self._build_ba_observation_mask()
            self.reproj = {}
            pixel_scale = self.features_2d.new_tensor((self.scale_w, self.scale_h))
            for index in range(self.N):
                observations = active & (self.camera_indices == index)
                points = self.tracking_points_3d_estimated[self.points_indices[observations]]
                pose = self.extrinsic_estimated[index].to(points)
                local = points @ pose[:3, :3].T + pose[:3, 3]
                pixels = self.features_2d[observations] * pixel_scale
                valid = torch.isfinite(local).all(dim=1) & (local[:, 2] > 0)
                self.reproj[index] = {'3d_points': local[valid], '2d_points': pixels[valid]}

        ReconstructionOptimizer.bundle_adjustment = export_sparse_observations
        ReconstructionOptimizer.filter_tracks_by_reprojection = lambda *_args, **_kwargs: 0
    elif ba == 'extra':
        from extra_ba import install
        install(output)

    if not depth_refine:
        def retain_depth_scale(self):
            self.scale = torch.ones(self.N)

        ReconstructionOptimizer.recompute_depth_scales = retain_depth_scale

    print(f'GLOB3R_GEOMETRY_OPTIONS ba={ba} loop_closure={loop_closure} depth_refine={depth_refine}', flush=True)


def main():
    wrapper=argparse.ArgumentParser(add_help=False)
    wrapper.add_argument('--rgbd-output',type=Path)
    wrapper.add_argument('--memory-cache',type=Path)
    wrapper.add_argument('--extra-ba',action='store_true')
    wrapper.add_argument('--ba', choices=('off', 'standard', 'extra'), default='standard')
    wrapper.add_argument('--no-loop-closure', action='store_true')
    wrapper.add_argument('--no-depth-refine', action='store_true')
    custom,arguments=wrapper.parse_known_args()
    from glob3r.inference.cli import build_parser,main as inference_main
    parser=build_parser(unordered=False)
    options=parser.parse_args(arguments)
    if options.unordered:
        parser.error('This pipeline launcher currently supports ordered image sequences only')
    if custom.rgbd_output is None:
        parser.error('Pass --rgbd-output for persistent final RGBD')
    if '--save_dense' not in arguments:
        arguments.append('--save_dense')
    from glob3r.inference.images import image_paths
    paths=image_paths(options.data_path,max(options.interval,1),[options.start,options.end])
    if custom.memory_cache is not None:
        import glob3r_memory
        glob3r_memory.install(custom.memory_cache)
    ba = 'extra' if custom.extra_ba else custom.ba
    depth_refine = not custom.no_depth_refine
    install_geometry_options(ba, not custom.no_loop_closure, depth_refine, custom.rgbd_output)
    metric_samples = install_metric_reference_hook(paths)
    install_final_rgbd_hook(custom.rgbd_output, paths, metric_samples=metric_samples,
                            ba=ba, depth_refine=depth_refine)
    inference_main(arguments)


if __name__=='__main__':
    main()
