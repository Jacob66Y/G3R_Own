# Single-image demo

The evaluated branch ports the existing editor, MoGe3/CuTR preparation and evaluated chunk-first generation. Supply separate `G3R_MOGE3_PYTHON`, `G3R_BOXFUSION_PYTHON` and `G3R_GENRECON_PYTHON` environments; the GenRecon environment needs FastAPI/uvicorn. Local paths must provide moge_checkpoint, cutr_checkpoint, ss_checkpoint, shape_checkpoint, texture_checkpoint, models_root and dino. All checkpoints and dependencies remain external. Set G3R_DEMO_DATA to a fresh local output directory.

`g3r demo --paths local_only/paths.local.yaml` starts uvicorn on127.0.0.1:8000. Uploaded inputs and each reconstruction revision are kept under the configured data directory. The depth and detector workers run only after a user submits an image. Review boxes and floor in the editor before reconstructing. Full-resolution PBR exports use the trained texture model. No old cohort, queue or bucket publisher is started.
