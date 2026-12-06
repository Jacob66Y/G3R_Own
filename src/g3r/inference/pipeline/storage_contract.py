"""Compare unchanged contracts across the explicit Review54 storage relocation."""
import os


def canonical(value):
    if os.environ.get('REVIEW54_AOSS_ONLY') != '1':
        return value
    destination = os.environ.get('REVIEW54_AOSS_ROOT', '').rstrip('/')
    legacy = os.environ.get('REVIEW54_LEGACY_ALIAS', '').rstrip('/')
    if not destination or not legacy:
        return value
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, list):
        return [canonical(v) for v in value]
    if isinstance(value, str):
        # No general realpath comparison: different checkpoint paths, scene
        # paths and arbitrary symlinks must still fail the immutable contract.
        for prefix in (legacy, '/mnt/share/L202500111/scannetpp_review54_benchmark_20261102'):
            if value == prefix or value.startswith(prefix + '/'):
                return destination + value[len(prefix):]
    return value


def equivalent(left, right):
    return canonical(left) == canonical(right)
