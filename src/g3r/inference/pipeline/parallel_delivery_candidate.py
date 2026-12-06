"""Independent final artifacts assembled concurrently, preserving byte order.

Opt-in assembly path, validated against serial artifact bytes. Each
task owns one (method, subset) and its private receipt; inputs are immutable.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from .common import write
from .delivery import assemble


def parallel_assemble(root,methods,stages,*,subsets=('room','objects','scene'),
                      include_geometry=True,include_texture=True,
                      receipt='complete.json',workers=4):
    if workers not in (1,2,4,8):raise ValueError('Delivery workers must be 1, 2, 4 or 8')
    if not methods or len(set(methods))!=len(methods):raise ValueError('Methods must be nonempty and unique')
    if not subsets or len(set(subsets))!=len(subsets):raise ValueError('Subsets must be nonempty and unique')
    if not set(methods)<={'direct','inverse_exponential'}:raise ValueError('Unknown SS method')
    if not set(subsets)<={'room','objects','scene'}:raise ValueError('Unknown delivery subset')
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(assemble,root,[method],stages,subsets=(subset,),
                 include_geometry=include_geometry,include_texture=include_texture,
                 receipt=f'parts/{Path(receipt).stem}_{method}_{subset}.json')
                 for method in methods for subset in subsets]
        results=[future.result() for future in futures]
    result=dict(results[0],elapsed_seconds=time.perf_counter()-started,methods=list(methods),
                subsets=list(subsets),artifacts=[a for r in results for a in r['artifacts']],
                assembly_workers=workers)
    write(Path(root)/'delivery'/receipt,result)
    return result
