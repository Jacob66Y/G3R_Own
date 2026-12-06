"""Native TinyExp experiment definitions for G3R training and inference.

Importable via ``python -m g3r.experiments.<name>`` (and re-exported by the
convenience scripts under the repository root ``tinyexp/``), so both
``launcher=mp`` (single-process / torchrun) and ``launcher=ray`` (multi-worker
Ray clusters) ship ``Exp`` by module reference without ``__main__`` pickling.
"""

__all__ = [
    "bbox14_train_exp",
    "evaluated_infer_exp",
    "omega_train_exp",
]
