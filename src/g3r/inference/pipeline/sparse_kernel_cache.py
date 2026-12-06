"""Share FlexGEMM tuning safely across independent inference processes.

The installed saver replaces the whole device dictionary with one worker's
local cache. Merge device/module/key entries instead. On a local miss, reload
other workers' entries before tuning, with one reentrant cross-process lock.
"""
import json
import os
from pathlib import Path
import time


def merge_caches(existing, incoming):
    result = {device: {module: dict(keys) for module, keys in modules.items()}
              for device, modules in existing.items()}
    for device, modules in incoming.items():
        for module, keys in modules.items():
            result.setdefault(device, {}).setdefault(module, {}).update(keys)
    return result


def enable():
    from filelock import FileLock
    import flex_gemm.utils.autotuner as tuner
    if getattr(tuner, '_genrecon_shared_cache', False):
        return
    path = Path(tuner.AUTOTUNE_CACHE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    tune_lock = FileLock(str(path) + '.tuning.lock')

    def save(path_override=None):
        target = Path(path_override or path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(target) + '.lock'):
            existing = json.loads(target.read_text()) if target.exists() else {}
            merged = merge_caches(existing, tuner.get_autotune_cache())
            temp = target.with_name(target.name + '.tmp')
            temp.write_text(json.dumps(merged, indent=2))
            temp.replace(target)

    def refresh():
        with FileLock(str(path) + '.lock'):
            existing = json.loads(path.read_text()) if path.exists() else {}
        tuner.load_autotune_cache(merge_caches(existing, tuner.get_autotune_cache()))

    old_call = tuner.PersistentCacheAutoTuner.__call__
    def call(self, *args, **kwargs):
        values = self._args_to_kwargs(args, kwargs)
        key = str(self.key_fn(*args, **kwargs) if self.key_fn else tuple(values[k] for k in self.key))
        if key in self.cache:
            return old_call(self, *args, **kwargs)
        start = time.perf_counter()
        with tune_lock:
            refresh()
            reused = key in self.cache
            result = old_call(self, *args, **kwargs)
        print('[SHARED AUTOTUNE]', self.kernel.__name__, 'reused' if reused else 'new',
              round(time.perf_counter()-start, 3), 's', flush=True)
        return result

    old_run = tuner.TritonPersistentCacheAutotuner.run
    def run(self, *args, **kwargs):
        values = dict(zip(self.arg_names, args)); values.update(kwargs)
        values = {k: v for k, v in values.items() if k in self.arg_names}
        keys = [values[k] for k in self.keys if k in values]
        keys += [str(v.dtype) for v in values.values() if hasattr(v, 'dtype')]
        key = str(tuple(keys))
        if len(self.configs) <= 1 or key in self.cache:
            return old_run(self, *args, **kwargs)
        start = time.perf_counter()
        with tune_lock:
            refresh()
            reused = key in self.cache
            result = old_run(self, *args, **kwargs)
        print('[SHARED TRITON AUTOTUNE]', self.base_fn.__name__, 'reused' if reused else 'new',
              round(time.perf_counter()-start, 3), 's', flush=True)
        return result

    tuner.save_autotune_cache = save
    if os.environ.get('GENRECON_AUTOTUNE_MERGE_ONLY','0')=='1':
        # Preserve every worker's entries without changing kernel dispatch,
        # tuning decisions, or refresh behavior in the current process.
        tuner._genrecon_shared_cache=True
        tuner._genrecon_shared_cache_mode='merge_only'
        return
    tuner.PersistentCacheAutoTuner.__call__ = call
    tuner.TritonPersistentCacheAutotuner.run = run
    tuner._genrecon_shared_cache = True
    tuner._genrecon_shared_cache_mode='refresh_and_merge'
