from pathlib import Path
import torch

def share(target, source_cache, source_case):
    source_case = Path(source_case)
    if target.dense_condition_cache:
        raise ValueError('Attach shared conditions before the second worker begins sampling')
    # The paired worker already verifies identical plans and SS/shape models.
    # Check the actual immutable field files as well, including symlink forks.
    for field in target.fields:
        name = 'global_' + field + '.pt'
        if not (source_case/'cache'/name).samefile(target.dest/'cache'/name):
            raise ValueError('Paired workers do not use the same prepared feature field: ' + field)
    for (sample, field), value in source_cache.items():
        if field not in target.fields or value.device.type != 'cpu' or value.ndim != 2:
            raise ValueError('Unexpected prepared dense-condition cache entry')
    target.dense_condition_cache = source_cache
    return dict(shared_cpu_condition_dictionary=True, source_case=str(source_case),
                initial_entries=len(source_cache), predictions_reused=False)
