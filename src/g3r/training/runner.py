import argparse
import glob
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from easydict import EasyDict as edict

from g3r import datasets, trainers
from g3r.utils.checkpoint_utils import verify_integrity_manifest
from g3r.utils.dist_utils import setup_dist
from g3r.utils.model_wrapper_utils import build_single_model


def checkpoint_bundle_filenames(cfg, step):
    """Build the coordinated model, EMA, and resume-state bundle names."""
    ema_rate = cfg.trainer.args.get("ema_rate", 0.9999)
    ema_rates = [ema_rate] if isinstance(ema_rate, (int, float)) else ema_rate
    filenames = []
    for model_name in cfg.models:
        filenames.append(f"{model_name}_step{step:07d}.pt")
        for rate in ema_rates:
            filenames.append(f"{model_name}_ema{rate}_step{step:07d}.pt")
    filenames.append(f"misc_step{step:07d}.pt")
    return filenames


def find_ckpt(cfg):
    """Find the newest complete checkpoint, optionally verifying SHA-256."""
    cfg["load_ckpt"] = None
    if cfg.load_dir != "":
        if cfg.ckpt == "latest":
            files = glob.glob(os.path.join(cfg.load_dir, "ckpts", "misc_step*.pt"))
            candidates = sorted(
                {
                    int(os.path.basename(path).split("step")[-1].split(".")[0])
                    for path in files
                },
                reverse=True,
            )
            integrity = bool(cfg.trainer.args.get("checkpoint_integrity", False))
            if integrity and candidates:
                checkpoint_dir = Path(cfg.load_dir) / "ckpts"
                for step in candidates:
                    valid, reason = verify_integrity_manifest(
                        checkpoint_dir,
                        step,
                        checkpoint_bundle_filenames(cfg, step),
                    )
                    if valid:
                        cfg.load_ckpt = step
                        print(f"[resume] verified checkpoint step {step} with SHA-256 manifest")
                        break
                    print(f"[resume] rejecting checkpoint step {step}: {reason}")
                if cfg.load_ckpt is None:
                    raise RuntimeError(
                        "Checkpoint files exist, but no complete integrity-verified "
                        "bundle is available for auto-resume. Use a fresh output "
                        "directory or repair the checkpoint set."
                    )
            elif candidates:
                cfg.load_ckpt = candidates[0]
        elif cfg.ckpt == "none":
            cfg.load_ckpt = None
        else:
            cfg.load_ckpt = int(cfg.ckpt)
            if bool(cfg.trainer.args.get("checkpoint_integrity", False)):
                checkpoint_dir = Path(cfg.load_dir) / "ckpts"
                valid, reason = verify_integrity_manifest(
                    checkpoint_dir,
                    cfg.load_ckpt,
                    checkpoint_bundle_filenames(cfg, cfg.load_ckpt),
                )
                if not valid:
                    raise RuntimeError(
                        f"Requested checkpoint step {cfg.load_ckpt} failed integrity verification: {reason}"
                    )
    return cfg


def setup_rng(rank):
    torch.manual_seed(rank)
    torch.cuda.manual_seed_all(rank)
    np.random.seed(rank)
    random.seed(rank)


def get_model_summary(model):
    model_summary = "Parameters:\n"
    model_summary += "=" * 128 + "\n"
    model_summary += f'{"Name":<{72}}{"Shape":<{32}}{"Type":<{16}}{"Grad"}\n'
    num_params = 0
    num_trainable_params = 0
    for name, param in model.named_parameters():
        model_summary += f"{name:<{72}}{str(param.shape):<{32}}{str(param.dtype):<{16}}{param.requires_grad}\n"
        num_params += param.numel()
        if param.requires_grad:
            num_trainable_params += param.numel()
    model_summary += "\n"
    model_summary += f"Number of parameters: {num_params}\n"
    model_summary += f"Number of trainable parameters: {num_trainable_params}\n"
    return model_summary


def main(local_rank, cfg):
    # Set up distributed training
    rank = cfg.node_rank * cfg.num_gpus + local_rank
    world_size = cfg.num_nodes * cfg.num_gpus
    if world_size > 1:
        setup_dist(rank, local_rank, world_size, cfg.master_addr, cfg.master_port)

    # Seed rngs
    setup_rng(rank)

    # Load data
    train_dataset = getattr(datasets, cfg.dataset.name)(cfg.data_dir, **cfg.dataset.args)
    val_dataset = None
    if cfg.val_data_dir is not None:
        val_dataset = getattr(datasets, cfg.dataset.name)(cfg.val_data_dir, **cfg.dataset.args)

    # Build model
    model_dict = {name: build_single_model(model_cfg).cuda() for name, model_cfg in cfg.models.items()}

    # Model summary
    if rank == 0:
        for name, backbone in model_dict.items():
            model_summary = get_model_summary(backbone)
            print(f"\n\nBackbone: {name}\n" + model_summary)
            with open(os.path.join(cfg.output_dir, f"{name}_model_summary.txt"), "w") as fp:
                print(model_summary, file=fp)

    # Build trainer
    trainer = getattr(trainers, cfg.trainer.name)(
        model_dict,
        train_dataset,
        val_dataset=val_dataset,
        **cfg.trainer.args,
        output_dir=cfg.output_dir,
        load_dir=cfg.load_dir,
        step=cfg.load_ckpt,
    )

    # Train
    if not cfg.tryrun:
        if cfg.profile:
            trainer.profile()
        else:
            trainer.run()


if __name__ == "__main__":
    # Arguments and config
    parser = argparse.ArgumentParser()
    ## config
    parser.add_argument("--config", type=str, required=True, help="Experiment config file")
    ## io and resume
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--load_dir", type=str, default="", help="Load directory, default to output_dir")
    parser.add_argument(
        "--ckpt", type=str, default="latest", help="Checkpoint step to resume training, default to latest"
    )
    parser.add_argument("--data_dir", type=str, default="./data/", help="Data directory")
    parser.add_argument("--val_data_dir", type=str, default=None, help="Validation data directory")
    parser.add_argument("--auto_retry", type=int, default=3, help="Number of retries on error")
    parser.add_argument("--max_steps", type=int, default=None, help="Override trainer.args.max_steps from the config")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one train/validation/save step with minimal dataloader settings",
    )
    ## dubug
    parser.add_argument("--tryrun", action="store_true", help="Try run without training")
    parser.add_argument("--profile", action="store_true", help="Profile training")
    ## multi-node and multi-gpu
    parser.add_argument("--num_nodes", type=int, default=1, help="Number of nodes")
    parser.add_argument("--node_rank", type=int, default=0, help="Node rank")
    parser.add_argument("--num_gpus", type=int, default=-1, help="Number of GPUs per node, default to all")
    parser.add_argument("--master_addr", type=str, default="localhost", help="Master address for distributed training")
    parser.add_argument("--master_port", type=str, default="12345", help="Port for distributed training")
    opt = parser.parse_args()
    opt.load_dir = opt.load_dir if opt.load_dir != "" else opt.output_dir
    opt.num_gpus = torch.cuda.device_count() if opt.num_gpus == -1 else opt.num_gpus
    ## Load config
    from g3r.inference.settings import read_config
    config = read_config(opt.config)
    ## Apply CLI overrides to config
    if opt.max_steps is not None:
        print(f"[override] trainer.args.max_steps: {config['trainer']['args'].get('max_steps')} -> {opt.max_steps}")
        config["trainer"]["args"]["max_steps"] = opt.max_steps
    if opt.smoke:
        smoke_overrides = {
            "max_steps": 1,
            "batch_size_per_gpu": 1,
            "batch_split": 1,
            "num_workers_per_gpu": 1,
            "i_val": 1,
            "i_save": 1,
            "i_log": 1,
            "i_print": 1,
            "i_sample": 1000000,
            "skip_dataset_snapshot": True,
            "skip_initial_snapshot": True,
            "skip_final_snapshot": True,
        }
        print(f"[smoke] trainer overrides: {json.dumps(smoke_overrides, sort_keys=True)}")
        config["trainer"]["args"].update(smoke_overrides)
    ## Combine arguments and config
    cfg = edict()
    cfg.update(opt.__dict__)
    cfg.update(config)
    print("\n\nConfig:")
    print("=" * 80)
    print(json.dumps(cfg.__dict__, indent=4))

    # Prepare output directory
    if cfg.node_rank == 0:
        os.makedirs(cfg.output_dir, exist_ok=True)
        ## Save command and config
        with open(os.path.join(cfg.output_dir, "command.txt"), "w") as fp:
            print(" ".join(["python"] + sys.argv), file=fp)
        with open(os.path.join(cfg.output_dir, "config.json"), "w") as fp:
            json.dump(config, fp, indent=4)

    # Run
    if cfg.auto_retry == 0:
        cfg = find_ckpt(cfg)
        if cfg.num_gpus > 1:
            mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
        else:
            main(0, cfg)
    else:
        for rty in range(cfg.auto_retry):
            try:
                cfg = find_ckpt(cfg)
                if cfg.num_gpus > 1:
                    mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
                else:
                    main(0, cfg)
                break
            except Exception as e:
                print(f"Error: {e}")
                print(f"Retrying ({rty + 1}/{cfg.auto_retry})...")
