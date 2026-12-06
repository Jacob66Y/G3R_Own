import gc,os
from pathlib import Path
from .context import *


def shape(k,ss,shape,partition,methods=None):
    from g3r.inference.pipeline.common import method_scope
    with method_scope(methods):return _shape(k,ss,shape,partition)

def _shape(k,ss,shape,partition):
    import torch
    from g3r.inference.pipeline import common,stages
    from g3r.inference.pipeline.features import load
    from g3r.modules.sparse import SparseTensor
    from g3r.pipelines.joint_decode import joint_decode_shape
    from g3r.inference.pipeline.ss_helpers import relative
    from g3r.inference.pipeline.empty_decode import EmptyDecodedSupport
    root=runtime(k,ss,partition,shape);setup(root,'shape')
    class GeometryWorker(stages.Worker):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            # Read the canonical upstream cache: AOSS directory symlinks can
            # appear as empty ordinary files on a different worker host.
            self.ss_predictions_root=ssroot(k,ss,partition)/'cases/scene/cache/ss_predictions'
            self.async_meshes={};self.mesh_writes=[];self.mesh_writer=None
            if os.environ.get('REVIEW54_THROUGHPUT')=='1':
                from g3r.inference.pipeline.mesh_publish import Publisher
                workers=1
                if os.environ.get('REVIEW54_ADAPTIVE_OBJECTS')=='1':
                    workers=2 if os.environ.get('REVIEW54_CPU_GEOMETRY_ACTIVE')=='1' else 4
                self.mesh_writer=Publisher(workers=workers)
        def export_shape(self,root,mesh,matrix):
            if self.mesh_writer is None or '/cache/' not in str(root):return super().export_shape(root,mesh,matrix)
            assert torch.isfinite(mesh.vertices).all()
            # Copy GPU outputs before returning. The writer touches only CPU
            # arrays and uses the unchanged AFS/overflow atomic writer.
            # Include float64/int64 Trimesh storage, transform intermediates and
            # serialized PLY in the admission estimate, before copying tensors.
            size=(mesh.vertices.numel()+mesh.faces.numel())*4*8
            self.mesh_writer.reserve(size)
            data=(mesh.vertices.float().cpu().numpy(),mesh.faces.int().cpu().numpy(),matrix,size)
            self.async_meshes[str(root)]=data
        def finish_exports(self,close=False):
            try:
                if self.mesh_writer is not None:self.mesh_writer.finish()
                super().finish_exports(close=close)
            finally:
                if close and self.mesh_writer is not None:self.mesh_writer.finish(close=True)
        def deliver_shape(self,row,method,native,joint):
            # Native component stays once as evaluation scratch. Latents are the
            # permanent per-component deliverable, not redundant per-chunk PLYs.
            out=self.out/('object_'+row['component_id']);out.mkdir(parents=True,exist_ok=True)
            record=dict(complete=True,empty=False,sample_id=row['sample_id'],native_mesh=str(native/'mesh_world.ply'))
            summary=out/('summary_'+method+'.json')
            data=self.async_meshes.pop(str(native),None)
            if data is None:write(summary,record)
            else:
                def publish():
                    import trimesh
                    vertices,faces,matrix,_=data
                    world=trimesh.Trimesh(vertices,faces,process=False)
                    world.apply_transform(matrix)
                    native.mkdir(parents=True,exist_ok=True)
                    world.export(native/'mesh_world.ply')
                    write(summary,record)
                self.mesh_writer.submit(data[3],publish)
        @torch.inference_mode()
        def room_decode(self):
            for model in self.models.values():model.cpu()
            torch.cuda.empty_cache();lookup={r['sample_id']:r for r in self.plan['rows']}
            for method in self.methods:
                dest=self.out/'room'/method
                if (dest/'complete.json').exists():continue
                saved=load(dest/'endpoints.pt');rows=[lookup[x] for x in saved['rows']]
                if not rows:
                    write(dest/'complete.json',dict(complete=True,empty=True));continue
                raw=[SparseTensor(v.cuda(),c.cuda())*self.norm['shape'][0]+self.norm['shape'][1] for v,c in zip(saved['shape'],saved['coords'])]
                try:
                    with common.timed('shape_joint_decode',method=method):
                        mesh,aabb,grid,context,meta=joint_decode_shape(self.shape_decoder,raw,relative(rows),max_chunks_per_group=4,max_inflated_voxels=50000)
                    empty=not len(mesh.faces)
                    final_method=method==self.methods[-1]
                    world=None
                    if not empty:
                        if final_method:
                            import trimesh
                            assert torch.isfinite(mesh.vertices).all()
                            world=trimesh.Trimesh(mesh.vertices.float().cpu().numpy(),mesh.faces.int().cpu().numpy(),process=False)
                            world.apply_transform(rows[0]['bbox_to_world'])
                        else:self.export_shape(dest,mesh,rows[0]['bbox_to_world'])
                    del mesh,context
                except EmptyDecodedSupport:empty=True;world=None
                del raw;gc.collect();torch.cuda.empty_cache()
                if method==self.methods[-1]:
                    from g3r.storage import phases
                    phases.enable_cpu_tail('shape_mesh_publication',phases.mesh_ram_budget(0 if world is None else world.vertices.nbytes+world.faces.nbytes))
                    if world is not None:
                        dest.mkdir(parents=True,exist_ok=True);world.export(dest/'mesh_world.ply')
                        del world
                write(dest/'complete.json',dict(complete=True,empty=empty,joint_decode=True,halo_coarse_voxels=16,max_chunks_per_group=4,max_inflated_voxels=50000))
    w=GeometryWorker(common.manifest()['cases'][0],'configured')
    try:
        with common.timed('objects'):w.objects()
        if partition!='objects':
            with common.timed('room_sampling'):w.room_sample()
            with common.timed('room_decode'):w.room_decode()
        from g3r.storage import phases
        phases.enable_cpu_tail('shape_pending_publication',32)
    finally:w.finish_exports(close=True)
    write(root/('complete.json' if set(w.methods)==set(METHODS) else 'complete_'+w.methods[0]+'.json'),dict(complete=True,methods=w.methods,retained_endpoints=True,native_components='evaluation scratch'))
