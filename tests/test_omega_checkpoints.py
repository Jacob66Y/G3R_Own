import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from g3r.training.omega.data import Sampler
from g3r.preparation.omega.common import atomic_json, read, stamp, sha
from g3r.training.omega.storage import Stager
from g3r.utils.grad_clip_utils import AdaptiveGradClipper
from g3r.training.omega.train import save, verify_checkpoint, rng_state, restore_rng
if __name__ == '__main__':
    unittest.main()

class CheckpointTests(unittest.TestCase):

    def test_rng_restore_repeats_random_augmentation_sequence(self):
        import random
        with patch('torch.cuda.get_rng_state', return_value=torch.tensor([1, 2], dtype=torch.uint8)), patch('torch.cuda.set_rng_state') as restore_cuda:
            state = rng_state()
            expected = (torch.rand(5), np.random.rand(5), [random.random() for _ in range(5)])
            restore_rng(state)
            actual = (torch.rand(5), np.random.rand(5), [random.random() for _ in range(5)])
            torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
            np.testing.assert_array_equal(actual[1], expected[1])
            self.assertEqual(actual[2], expected[2])
            torch.testing.assert_close(restore_cuda.call_args.args[0], state['cuda'])

    def test_committed_checkpoint_restores_optimizer_ema_sampler_and_rng(self):
        m = torch.nn.Linear(3, 2)
        opt = torch.optim.AdamW(m.parameters(), lr=0.003)
        sampler = Sampler([np.arange(100), np.arange(100, 200)])
        clip = AdaptiveGradClipper(max_norm=1)
        m(torch.ones(1, 3)).square().mean().backward()
        clip(m.parameters())
        opt.step()
        sampler.batch(0)
        ema = {k: v.detach().clone() for (k, v) in m.state_dict().items()}
        fake_rng = {'marker': 'all rank state'}
        with tempfile.TemporaryDirectory() as tmp, patch('g3r.training.omega.train.dist.get_rank', return_value=0), patch('g3r.training.omega.train.dist.get_world_size', return_value=1), patch('g3r.training.omega.train.dist.barrier'), patch('g3r.training.omega.train.rng_state', return_value=fake_rng), patch('g3r.training.omega.train.dist.gather_object', side_effect=lambda obj, output, dst: output.__setitem__(0, obj)):
            root = Path(tmp)
            save(root, 1, m, opt, ema, sampler, clip, 'contract')
            folder = Path(read(root / 'latest.json')['folder'])
            self.assertEqual(verify_checkpoint(folder)['step'], 1)
            saved = torch.load(folder / 'training.pt', weights_only=False)
            self.assertEqual(saved['rng'], [fake_rng])
            self.assertEqual(saved['step'], 1)
            new = torch.nn.Linear(3, 2)
            new.load_state_dict(torch.load(folder / 'model.pt', weights_only=True))
            new_opt = torch.optim.AdamW(new.parameters())
            new_opt.load_state_dict(saved['optimizer'])
            new_sampler = Sampler(sampler.pools)
            new_sampler.load_state_dict(saved['sampler'])
            self.assertEqual(sampler.batch(1), new_sampler.batch(1))
            for (model, optim) in ((m, opt), (new, new_opt)):
                optim.zero_grad()
                model(torch.ones(1, 3)).square().mean().backward()
                optim.step()
            for (a, b) in zip(m.parameters(), new.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                save(root, 1, m, opt, ema, sampler, clip, 'contract')
            (folder / 'model.pt').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                verify_checkpoint(folder)