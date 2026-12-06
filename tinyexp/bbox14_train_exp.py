"""CLI entrypoint for ``g3r.experiments.bbox14_train_exp`` (supports launcher=mp and launcher=ray)."""

from tinyexp import store_and_run_exp

from g3r.experiments.bbox14_train_exp import Exp

if __name__ == "__main__":
    store_and_run_exp(Exp)
