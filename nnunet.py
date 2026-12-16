"""nnU-Net v2 (2D) training and prediction for gland-stroma segmentation.
The network, patch size, batch size, normalization, optimizer and augmentation
are nnU-Net's own automatic choices.
"""

import argparse
import os
import tempfile
from pathlib import Path

DATASET_ID = 101
DATASET_NAME = "Dataset101_EpiSeg"
CONFIGURATION = "2d"


def set_paths(workdir):
    """nnU-Net reads these variables when it is imported. Values already set win."""
    for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ.setdefault(name, str(Path(workdir).resolve() / name))
        os.makedirs(os.environ[name], exist_ok=True)


def pick_device(name):
    import torch
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    return torch.device(name)


def train(args):
    from nnunetv2.experiment_planning.plan_and_preprocess_api import (
        extract_fingerprints, plan_experiments, preprocess)
    from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint

    raw = Path(os.environ["nnUNet_raw"]) / DATASET_NAME
    if not (raw / "dataset.json").exists():
        raise SystemExit(f"{raw} not found. Run make_nnunet_dataset.py first.")

    plans = Path(os.environ["nnUNet_preprocessed"]) / DATASET_NAME / "nnUNetPlans.json"
    if not plans.exists() or args.replan:
        extract_fingerprints([DATASET_ID], check_dataset_integrity=True, num_processes=args.workers)
        plan_experiments([DATASET_ID])
        preprocess([DATASET_ID], configurations=(CONFIGURATION,), num_processes=(args.workers,))

    trainer = get_trainer_from_args(str(DATASET_ID), CONFIGURATION, args.fold,
                                    device=pick_device(args.device))
    trainer.num_epochs = args.epochs
    if args.iterations:                      # short runs for checking the setup
        trainer.num_iterations_per_epoch = args.iterations
        trainer.num_val_iterations_per_epoch = max(1, args.iterations // 5)
    maybe_load_checkpoint(trainer, args.resume, False)
    trainer.run_training()
    trainer.perform_actual_validation(False)
    print(f"Model saved in {trainer.output_folder}")


def predict(args):
    import numpy as np
    from PIL import Image
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    model_dir = (Path(os.environ["nnUNet_results"]) / DATASET_NAME
                 / f"nnUNetTrainer__nnUNetPlans__{CONFIGURATION}")
    device = pick_device(args.device)
    root = Path(args.images)
    images = sorted(p for p in root.rglob("*.png") if "mask" not in p.name.lower())
    if not images:
        raise SystemExit(f"No .png images under {root}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        inputs, outputs, names = [], [], []
        for path in images:
            # cancer/patch2_q0/x.png -> cancer__patch2_q0__x.png (what stitch_quarters.py reads)
            name = "__".join(path.relative_to(root).with_suffix("").parts)
            case = Path(tmp) / f"{name}_0000.png"
            Image.open(path).convert("RGB").save(case)
            inputs.append([str(case)])
            outputs.append(str(Path(tmp) / "pred" / name))
            names.append(name)

        predictor = nnUNetPredictor(device=device, perform_everything_on_device=device.type == "cuda")
        predictor.initialize_from_trained_model_folder(str(model_dir), use_folds=(args.fold,),
                                                       checkpoint_name="checkpoint_final.pth")
        predictor.predict_from_files(inputs, outputs, num_processes_preprocessing=args.workers,
                                     num_processes_segmentation_export=args.workers)

        for name in names:
            label = np.array(Image.open(Path(tmp) / "pred" / f"{name}.png"))
            Image.fromarray(((label > 0) * 255).astype(np.uint8)).save(out / f"{name}.png")
    print(f"Saved {len(names)} masks to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workdir", default="nnunet_data")
    common.add_argument("--fold", type=int, default=0)
    common.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    common.add_argument("--workers", type=int, default=2)

    p = sub.add_parser("train", parents=[common])
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--iterations", type=int, help="training iterations per epoch (nnU-Net default: 250)")
    p.add_argument("--replan", action="store_true", help="redo planning and preprocessing")
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint")

    p = sub.add_parser("predict", parents=[common])
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)

    args = parser.parse_args()
    set_paths(args.workdir)
    {"train": train, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
