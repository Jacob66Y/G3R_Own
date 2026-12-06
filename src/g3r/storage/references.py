from pathlib import Path
from .safety import check_path
def resolve(path):
    check_path(path)
    return Path(path)
