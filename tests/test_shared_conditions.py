from types import SimpleNamespace
import os
import torch
import pytest
from g3r.conditions.shared import share

def test_share_requires_identical_immutable_field_files(tmp_path):
    source=tmp_path/'source';target=tmp_path/'target'
    for p in (source,target):(p/'cache').mkdir(parents=True)
    (source/'cache/global_ss.pt').write_bytes(b'fixture')
    os.link(source/'cache/global_ss.pt',target/'cache/global_ss.pt')
    worker=SimpleNamespace(dest=target,fields=['ss'],dense_condition_cache={})
    cache={('sample','ss'):torch.zeros(2,3)}
    assert share(worker,cache,source)['shared_cpu_condition_dictionary']
    assert worker.dense_condition_cache is cache
    worker.dense_condition_cache={}
    (target/'cache/global_ss.pt').unlink()
    (target/'cache/global_ss.pt').write_bytes(b'different')
    with pytest.raises(ValueError,match='same prepared feature field'):share(worker,cache,source)
