"""Wait for atomically published observations from the scene coordinator."""
from pathlib import Path
import time


def wait_for_observation(path,root,timeout=600):
    path=Path(path);failure=Path(root)/'observed_encode_failed.json'
    deadline=time.monotonic()+timeout
    while not path.is_file():
        if failure.exists():raise RuntimeError('Observed encoding failed: '+failure.read_text())
        if time.monotonic()>=deadline:raise TimeoutError('Observation not published: '+str(path))
        time.sleep(.05)
    return path
