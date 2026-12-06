import unittest
from types import SimpleNamespace
import torch
from g3r.inference.pipeline.empty_decode import EmptyDecodedSupport,guard_empty_subdivision

class SparseChannel2Spatial(torch.nn.Module):
    def forward(self,x):return x

class EmptyDecodeTests(unittest.TestCase):
    def test_empty_is_explicit_and_hooks_are_removed(self):
        decoder=SparseChannel2Spatial()
        empty=SimpleNamespace(coords=torch.empty(0,4,dtype=torch.int32))
        with self.assertRaises(EmptyDecodedSupport):
            with guard_empty_subdivision(decoder):decoder(empty)
        self.assertEqual(len(decoder._forward_hooks),0)
        self.assertIs(decoder(empty),empty)
    def test_nonempty_is_unchanged(self):
        decoder=SparseChannel2Spatial()
        value=SimpleNamespace(coords=torch.ones(4,4,dtype=torch.int32),feats=torch.randn(4,8))
        with guard_empty_subdivision(decoder):self.assertIs(decoder(value),value)
        self.assertEqual(len(decoder._forward_hooks),0)
    def test_unrelated_errors_propagate(self):
        class Bad(torch.nn.Module):
            def forward(self,x):raise IndexError('unrelated')
        with self.assertRaisesRegex(IndexError,'unrelated'):
            with guard_empty_subdivision(Bad()):Bad()(None)

if __name__=='__main__':unittest.main()
