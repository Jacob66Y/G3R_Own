"""Enforce the user's AOSS stop before filesystem traversal."""
import os
import sys
from pathlib import Path
_INSTALLED=False
_BLOCKED=('/mnt/aoss','/oss_jiarui')

def _reject(path):
    if any(path==p or path.startswith(p+'/') for p in _BLOCKED):
        raise PermissionError('AOSS operations are stopped: '+path)

def check_path(path):
    if not isinstance(path,(str,bytes,os.PathLike)):return
    absolute=os.path.abspath(os.fsdecode(path))
    _reject(absolute)
    # Resolve aliases component by component, rejecting a bucket target before
    # reading any component beneath it. No stat/open of a bucket is necessary.
    for _ in range(40):
        parts=Path(absolute).parts
        current=parts[0]
        for index,part in enumerate(parts[1:],1):
            current=os.path.join(current,part)
            _reject(current)
            try:target=os.readlink(current)
            except OSError:continue
            absolute=os.path.abspath(os.path.join(os.path.dirname(current),target,*parts[index+1:]))
            _reject(absolute)
            break
        else:return
    raise OSError('Too many symbolic links: '+absolute)

def install_guard():
    global _INSTALLED
    if _INSTALLED:return
    def audit(event,args):
        if event in ('open','os.listdir','os.scandir','os.chdir','os.mkdir','os.remove','os.rmdir','os.rename','os.symlink','os.link'):
            for arg in args[:2]:check_path(arg)
    sys.addaudithook(audit)
    _INSTALLED=True
