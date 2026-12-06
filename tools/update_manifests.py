"""Refresh code_sha256.json, verify package SHA256SUMS, and refresh source_manifest.json."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
CODE_MANIFEST = SRC / 'g3r/resources/code_sha256.json'
SOURCE_MANIFEST = ROOT / 'docs/source_manifest.json'
SUFFIXES = {'.py', '.json', '.cpp', '.h', '.yaml'}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_code_manifest() -> dict[str, str]:
    records = {}
    for path in sorted(SRC.rglob('*')):
        if not path.is_file():
            continue
        rel = path.relative_to(SRC).as_posix()
        if rel == 'g3r/resources/code_sha256.json':
            continue
        if '__pycache__' in path.parts or path.suffix not in SUFFIXES:
            continue
        records[rel] = sha256(path)
    return records


def verify_package_sums() -> int:
    count = 0
    for sums in sorted(SRC.rglob('SHA256SUMS')):
        for line in sums.read_text().splitlines():
            if not line.strip():
                continue
            expected, name = line.split()
            target = sums.parent / name
            if not target.is_file():
                raise FileNotFoundError(f'Missing file listed in {sums}: {name}')
            actual = sha256(target)
            if actual != expected:
                raise ValueError(f'SHA256SUMS mismatch in {sums}: {name}')
        count += 1
    return count


def refresh_source_manifest() -> int:
    if not SOURCE_MANIFEST.is_file():
        return 0
    manifest = json.loads(SOURCE_MANIFEST.read_text())
    for entry in manifest.get('files', []):
        dest = ROOT / entry['destination']
        if not dest.is_file():
            raise FileNotFoundError(f'Missing provenance destination: {entry["destination"]}')
        digest = sha256(dest)
        entry['sha256'] = digest
        if 'source_sha256' in entry:
            entry['modified'] = digest != entry['source_sha256']
    SOURCE_MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    return len(manifest.get('files', []))


def refresh_package_sums() -> int:
    count = 0
    for sums in sorted(SRC.rglob('SHA256SUMS')):
        lines = []
        for line in sums.read_text().splitlines():
            if not line.strip():
                continue
            _, name = line.split()
            target = sums.parent / name
            if not target.is_file():
                raise FileNotFoundError(f'Missing file listed in {sums}: {name}')
            lines.append(f'{sha256(target)}  {name}')
        sums.write_text('\n'.join(lines) + '\n')
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify manifests without rewriting them')
    parser.add_argument('--refresh-sums', action='store_true', help='Recompute per-package SHA256SUMS before refreshing manifests')
    args = parser.parse_args()

    records = build_code_manifest()
    if args.check:
        current = json.loads(CODE_MANIFEST.read_text())
        if current != records:
            raise ValueError('src/g3r/resources/code_sha256.json is out of date; run tools/update_manifests.py')
        n_sums = verify_package_sums()
        print(f'Manifests verified: {len(records)} code files, {n_sums} SHA256SUMS files')
        return

    if args.refresh_sums:
        refresh_package_sums()
        records = build_code_manifest()
    CODE_MANIFEST.write_text(json.dumps(records, indent=2) + '\n')
    n_sums = verify_package_sums()
    n_src = refresh_source_manifest()
    print(f'Updated manifests: {len(records)} code files, {n_sums} SHA256SUMS verified, {n_src} provenance records')


if __name__ == '__main__':
    main()
