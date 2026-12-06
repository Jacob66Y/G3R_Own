from pathlib import Path
import tempfile,unittest
from g3r.preparation.shape_targets.prepare import initialize
from g3r.preparation.shape_targets.common import atomic_json

class ShapePreparationTests(unittest.TestCase):
    def test_shape_plan_freezes_explicit_dino_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'target'; cache = root/'cache'
            atomic_json(target/'dataset_contract.json', {'clean_root':'raw', 'base_control':'control'})
            atomic_json(cache/'dataset_contract.json', {'target_cache':str(target)})
            pool = root/'pool.json'; atomic_json(pool, {'parts':[]})
            checkpoint = root/'shape.pt'; checkpoint.write_bytes(b'fixture')
            output = root/'out'
            contract = initialize(pool, cache, output, checkpoint, '/app/models', dino='/models/custom-dino')
            self.assertEqual(contract['dino_root'], '/models/custom-dino')
            self.assertEqual(initialize(pool, cache, output, checkpoint, '/app/models', dino='/models/custom-dino'), contract)
            with self.assertRaisesRegex(ValueError, 'contract changed'):
                initialize(pool, cache, output, checkpoint, '/app/models', dino='/models/other-dino')


if __name__ == '__main__':
    unittest.main()
