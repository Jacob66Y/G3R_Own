"""Reject private artifacts from the tracked tree and distributions."""
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[1]
files=subprocess.check_output(['git','--git-dir='+str(root/'.git'),'--work-tree='+str(root),'ls-files'],text=True).splitlines()
bad=[p for p in files if p.startswith(('local_only/','multi_level_recon/','datasets/','weights/','outputs/','checkpoints/')) or p.endswith(('.pt','.pth','.safetensors','.npz','.npy'))]
assert not bad,bad
print('Tracked tree contains no excluded artifacts:',len(files),'files')
