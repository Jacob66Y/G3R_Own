"""Texture velocity on fixed GT support, with the shared observed-shape conditions."""
import torch
from torch import nn
from ..modules import sparse as sp
from .shape_tsdf_observed_flow import ShapeTSDFObservedFlowModel


class TextureTSDFObservedFlowModel(ShapeTSDFObservedFlowModel):
    def add_projections(self,*args,**kwargs):
        """New global adapter for cached SHAPE globals, plus independent spatial CNN.

        Both injection paths start at zero; released texture image/shape DiT
        weights remain. This deliberately does not reuse the texture aggregator's
        learned global projections with a different stage's feature distribution.
        """
        super().add_projections(*args,**kwargs)
        for layer in self.proj_linears:
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,x,t,cond,concat_cond=None,**kwargs):
        """Concatenate clean normalized GT shape after noisy texture channels."""
        if concat_cond is None or not torch.equal(x.coords,concat_cond.coords):
            raise ValueError('Texture and shape must have identical ordered support')
        if x.feats.shape[1]!=32 or concat_cond.feats.shape[1]!=32:raise ValueError('Expected 32+32 channels')
        return super().forward(sp.sparse_cat([x,concat_cond],dim=-1),t,cond)
