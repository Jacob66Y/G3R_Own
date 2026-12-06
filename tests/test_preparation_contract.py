import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from g3r.preparation.bbox12.common import validate_row, TARGET_SCHEMA, SOURCES, check_depth
from g3r.preparation.bbox12.directory_lock import directory_lock
from g3r.preparation.bbox12.geometry import TSDF_INDEX, OBSERVATION_INDEX


class ContractTests(unittest.TestCase):
    def test_three_sources_and_test_exclusion(self):
        row=dict(schema=TARGET_SCHEMA,sample_id='sample',scene_id='scene',kind='chunk',pool='trainval',split='val',sources={s:s+'.pt' for s in SOURCES})
        validate_row(row,TARGET_SCHEMA,'trainval')
        bad=copy.deepcopy(row);bad['sources'].pop('vggt')
        with self.assertRaises(ValueError):validate_row(bad,TARGET_SCHEMA,'trainval')
        bad=copy.deepcopy(row);bad['split']='test'
        with self.assertRaises(ValueError):validate_row(bad,TARGET_SCHEMA,'trainval')

    def test_depth_channel_values_and_schema(self):
        from g3r.preparation.bbox12.common import NATIVE_SCHEMA
        row=dict(sample_id='sample')
        field=dict(schema=NATIVE_SCHEMA,sample_id='sample',contract_hash='contract',resolution=64,truncation_m=.025,
                   tsdf=np.zeros((64,)*3,np.float32),observation=np.zeros((64,)*3,np.uint8))
        check_depth(field,row,'contract')
        self.assertEqual((TSDF_INDEX,OBSERVATION_INDEX),(12,13))
        field['tsdf'][0,0,0]=.5
        with self.assertRaises(ValueError):check_depth(field,row,'contract')
        field['tsdf'][0,0,0]=0
        field['resolution']=32
        with self.assertRaises(ValueError):check_depth(field,row,'contract')

    def test_directory_lock_no_flock_duplicate_and_cleanup(self):
        with tempfile.TemporaryDirectory() as d,patch('fcntl.flock',side_effect=AssertionError('NFS flock forbidden')):
            lock=Path(d)/'lock.d'
            with self.assertRaises(ValueError):
                with directory_lock(lock):
                    with self.assertRaises(RuntimeError):
                        with directory_lock(lock):pass
                    raise ValueError('test cleanup')
            self.assertFalse(lock.exists())


if __name__=='__main__':unittest.main()
