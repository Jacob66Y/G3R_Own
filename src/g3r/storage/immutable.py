from pathlib import Path
import tempfile,os
from g3r.inference.pipeline.common import sha

def copy_global_field(source, destination):
    """Keep immutable feature bytes readable across AOSS mount clients."""
    import shutil
    source, destination = Path(source), Path(destination)
    before = source.stat()
    if before.st_size == 0:
        raise ValueError(f'Empty global feature source: {source}')
    checksum = sha(source)
    if destination.is_file() and not destination.is_symlink():
        size = destination.stat().st_size
        if size:
            if size != before.st_size or sha(destination) != checksum:
                raise ValueError(f'Conflicting global feature reference: {destination}')
            return
    elif destination.is_symlink() and destination.resolve() != source.resolve():
        raise ValueError(f'Conflicting global feature reference: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('wb', dir=destination.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            os.fchmod(out.fileno(), 0o666)
            with source.open('rb') as inp:
                shutil.copyfileobj(inp, out, 8 << 20)
            out.flush(); os.fsync(out.fileno()); out.close()
            after = source.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or sha(temporary) != checksum:
                raise IOError(f'Global feature source changed while copying: {source}')
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
