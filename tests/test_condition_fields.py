import numpy as np
import torch
from g3r.inference.chunk_first.negative_condition import resample
from g3r.inference.chunk_first.voxel_condition import fields
from g3r.preparation.ss_coordinates import occupancy_from_native_coordinates

def test_generated_support_mapping_and_empty_fields():
    occ=np.zeros((64,64,64),bool);occ[20:24,21:25,22:26]=True
    np.testing.assert_array_equal(resample(occ,np.eye(4),np.eye(4)),occ)
    result=fields(occ);assert (result[64][0]<0).sum()==occ.sum()
    for n,(sdf,membership) in fields(np.zeros_like(occ)).items():
        assert sdf.shape==(n,n,n) and (sdf==1).all() and (membership==0).all()
    coords=torch.tensor([[0,0,0],[15,15,15],[16,16,16],[1023,1023,1023]],dtype=torch.int32)
    dense,support=occupancy_from_native_coordinates(coords)
    assert dense.sum()==3 and support.shape==(3,4)
    assert dense[0,0,0] and dense[1,1,1] and dense[63,63,63]
