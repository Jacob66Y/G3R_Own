"""Check a release archive against the current branch before distribution."""
import argparse
from pathlib import Path
import tarfile
import zipfile

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if args.archive.suffix=='.whl':
        with zipfile.ZipFile(args.archive) as archive:
            names=archive.namelist()
            for name in names:
                assert not name.startswith('genrecon/'),f'Removed legacy package present in wheel: {name}'
                if name.startswith('g3r/') and not name.endswith('/'):
                    source=root/'src'/name
                    assert source.is_file(),f'Stale file from another branch: {name}'
                    assert source.read_bytes()==archive.read(name),f'Source mismatch: {name}'
            assert any(name.endswith('/THIRD_PARTY_NOTICES.md') for name in names),'Missing third-party notices'
    else:
        with tarfile.open(args.archive) as archive:
            names=['/'.join(name.split('/')[1:]) for name in archive.getnames()]
    forbidden=('local_only/','multi_level_recon/','datasets/','weights/','outputs/','checkpoints/','results/','runs/','data/','models/','caches/')
    bad=[name for name in names if name.startswith(forbidden) or name.endswith(('.pt','.pth','.safetensors','.npz','.npy','.local.yaml')) or Path(name).name.startswith('.env')]
    assert not bad,bad
    print('Archive passed: no excluded artifacts; wheel sources match current branch:',args.archive)

if __name__=='__main__':main()
