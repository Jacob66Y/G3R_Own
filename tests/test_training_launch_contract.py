"""The recipe's data key must reach the SSD reader before model construction."""
import json
from unittest.mock import patch
import pytest
from g3r.training.omega import train

def test_training_recipe_data_key(tmp_path):
    path=tmp_path/'recipe.json'
    path.write_text(json.dumps(dict(data=str(tmp_path/'staged'),stage='ss',output=str(tmp_path/'new-run'),seed=20261027)))
    with patch.dict('os.environ',RANK='0',LOCAL_RANK='0'),patch('sys.argv',['train','--config',str(path)]),patch.object(train.torch.cuda,'set_device'),patch.object(train.dist,'init_process_group'),patch.object(train.dist,'get_world_size',return_value=8),patch.object(train.signal,'signal'),patch.object(train,'Dataset',side_effect=RuntimeError('reader reached')) as reader:
        with pytest.raises(RuntimeError,match='reader reached'):train.main()
    reader.assert_called_once_with(str(tmp_path/'staged'),'ss')
