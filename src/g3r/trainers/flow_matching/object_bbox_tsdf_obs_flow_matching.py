"""Nine-channel condition assembly; reuse the original full-condition loss/CFG."""
from .object_bbox_tsdf_flow_matching import ObjectBBoxTSDFConditionedFlowMatchingCFGTrainer


class ObjectBBoxTSDFObservedFlowMatchingCFGTrainer(ObjectBBoxTSDFConditionedFlowMatchingCFGTrainer):
    """Identical flow loss, deterministic validation and checkpoint implementation.

    Only the spatial input contract changes. Joint CFG dropout zeros image,
    global and all nine spatial channels together, including observation mask.
    """
    def _assemble_condition(self, image, cond_3d, bbox_tsdf):
        if cond_3d.ndim != 3 or tuple(cond_3d.shape[1:]) != (4096, 1024):
            raise ValueError(f'Expected global [B,4096,1024], got {cond_3d.shape}')
        if bbox_tsdf.ndim != 5 or tuple(bbox_tsdf.shape[1:]) != (9,32,32,32):
            raise ValueError(f'Expected bbox+TSDF+observed [B,9,32,32,32], got {bbox_tsdf.shape}')
        if image.shape[0] != cond_3d.shape[0] or image.shape[0] != bbox_tsdf.shape[0]:
            raise ValueError('Condition batch sizes differ')
        positive = {'cond_2D': self.encode_image(image), 'cond_3D': cond_3d, 'bbox_tsdf': bbox_tsdf}
        return positive, self._negative_condition(positive)
