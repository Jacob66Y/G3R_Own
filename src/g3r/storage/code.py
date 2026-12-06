"""Integrity of the consolidated import tree; independent of legacy deployments."""
import hashlib,json
from pathlib import Path
def verify():
    root=Path(__file__).resolve().parents[2]
    manifest=root/'g3r/resources/code_sha256.json'
    records=json.loads(manifest.read_text())
    for name,expected in records.items():
        path=root/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Consolidated code changed: '+name+'; update source identity and use a new run')
    return hashlib.sha256(manifest.read_bytes()).hexdigest()
