# SPDX-License-Identifier: AGPL-3.0-only
"""Explicit local train, evaluate, infer and synthetic smoke commands."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from .workflow import LABELS, assign_folds, fit, load_manifest, score, write_json


def default_config():
    return dict(epochs=15, warmup_epochs=3, batch_size=8, image_size=384,
                head_lr=3e-4, stage_lr=1e-5, weight_decay=1e-3, seed=20261024,
                threshold=.45, freeze_features=False, loss="bce", device="cpu")


def synthetic_manifest(directory, image_mode=False):
    """Create artificial inputs only; no anatomy or clinical data are simulated."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(23)
    samples = []
    for i in range(12):
        y = [int((i + j) % 3 == 0) if (i + j) % 5 else None for j in range(18)]
        y[-1] = None
        row = dict(id=f"synthetic-{i}", group_id=f"synthetic-group-{i // 2}",
                   participant_id=f"synthetic-person-{i // 2}", fold=i // 4 + 1, targets=y)
        if image_mode:
            filename = f"noise-{i}.png"
            Image.fromarray(rng.integers(0, 256, (32, 40, 3), dtype=np.uint8)).save(directory / filename)
            row["image"] = filename
        else:
            row["features"] = rng.normal(size=8).tolist()
        samples.append(row)
    payload = dict(schema_version=1, labels=LABELS, input_kind="roi_images" if image_mode else "features", samples=samples)
    if image_mode:
        payload["preprocessing"] = "prepared_roi_white_pad_v1"
    else:
        payload["feature_extractor_id"] = "synthetic-random-eight-v1"
    path = directory / "manifest.json"
    write_json(path, payload)
    return path


def smoke(include_convnext=False):
    reports = []
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="tongue-research-synthetic-") as directory:
        root = Path(directory)
        for kind in ([False, True] if include_convnext else [False]):
            source = root / ("roi" if kind else "features")
            manifest = synthetic_manifest(source, kind)
            config = default_config()
            config.update(epochs=2, warmup_epochs=1, image_size=32, batch_size=4, head_lr=.01)
            output = source / "run"
            report = fit(manifest, output, config, heldout_fold=1)
            measured = score(manifest, output / "model.pt", fold=1, evaluate=True)
            predicted = score(manifest, output / "model.pt", fold=1)
            if measured["macro_f1"] != report["metrics"]["macro_f1"]:
                raise AssertionError("Evaluation disagrees with training report")
            if not all(row["scores"][-1] is None for row in predicted["samples"]):
                raise AssertionError("Untrained output must remain null")
            reports.append({"kind": "convnext_roi" if kind else "frozen_features", "train_eval_infer": "PASS",
                            "checkpoint_reload_max_difference": report["checkpoint_reload_max_difference"],
                            "unknown_output_preserved": True})
    return {"status": "PASS", "scope": "synthetic_execution_only; not_historical_reproduction", "checks": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("manifest", type=Path)
    train.add_argument("output", type=Path)
    selection = train.add_mutually_exclusive_group(required=True)
    selection.add_argument("--heldout-fold", type=int)
    selection.add_argument("--cv", action="store_true")
    selection.add_argument("--final", action="store_true", help="Fit all supplied records; report training fit only")
    initialize = train.add_mutually_exclusive_group()
    initialize.add_argument("--initializer", type=Path, help="Local official torchvision ConvNeXt ImageNet state dict")
    initialize.add_argument("--initial-checkpoint", type=Path, help="Compatible research checkpoint for staged adaptation")
    for key, default in default_config().items():
        argument = "--" + key.replace("_", "-")
        if isinstance(default, bool):
            train.add_argument(argument, action="store_true")
        elif key == "loss":
            train.add_argument(argument, choices=("bce", "asl"), default=default)
        else:
            train.add_argument(argument, type=type(default), default=default)
    for name in ("evaluate", "infer"):
        command = commands.add_parser(name)
        command.add_argument("manifest", type=Path)
        command.add_argument("checkpoint", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--fold", type=int)
        command.add_argument("--device", default="cpu")
    split = commands.add_parser("split")
    split.add_argument("manifest", type=Path)
    split.add_argument("output", type=Path)
    split.add_argument("--folds", type=int, default=5)
    split.add_argument("--seed", type=int, default=20261024)
    demo = commands.add_parser("smoke")
    demo.add_argument("--convnext", action="store_true")
    args = parser.parse_args()
    if args.command == "smoke":
        result = smoke(args.convnext)
    elif args.command == "train":
        config = {k: getattr(args, k) for k in default_config()}
        if args.cv:
            if args.output.exists():
                raise FileExistsError("CV output directory already exists")
            payload = load_manifest(args.manifest)
            folds = sorted({row["fold"] for row in payload["samples"]})
            if len(folds) < 2:
                raise ValueError("Cross-validation requires at least two folds")
            for fold in folds:
                fit(args.manifest, args.output / f"fold-{fold}", config, fold, args.initializer, args.initial_checkpoint)
            # Pool held-out scores, never fold means, for overall metrics.
            from .workflow import batch_inputs, make_model, metrics, predict, read_checkpoint
            scores = np.full((len(payload["samples"]), 18), np.nan)
            observed = []
            for fold in folds:
                saved = read_checkpoint(args.output / f"fold-{fold}" / "model.pt")
                indices = [i for i, row in enumerate(payload["samples"]) if row["fold"] == fold]
                rows = [payload["samples"][i] for i in indices]
                net = make_model(saved["input_kind"], saved["config"]["feature_dimension"]).to(config["device"])
                net.load_state_dict(saved["state_dict"])
                scores[indices] = predict(net, rows, payload, args.manifest.resolve().parent, saved["config"], torch.device(config["device"]))
                for row in rows:
                    for j, n in enumerate(saved["observed_per_label"]):
                        if not n:
                            row["targets"][j] = None
                observed.append(saved["observed_per_label"])
            result = metrics(payload["samples"], scores, config["threshold"])
            result.update(interpretation="development_oof", folds=folds, observed_training_per_fold=observed, one_prediction_per_sample=True)
            write_json(args.output / "oof_metrics.json", result)
        else:
            result = fit(args.manifest, args.output, config, args.heldout_fold, args.initializer, args.initial_checkpoint)
    elif args.command == "split":
        payload = load_manifest(args.manifest, require_folds=False)
        payload["samples"] = assign_folds(payload["samples"], args.folds, args.seed)
        if payload["input_kind"] == "roi_images" and args.output.resolve().parent != args.manifest.resolve().parent:
            raise ValueError("Write split manifests alongside image manifests to preserve relative paths")
        write_json(args.output, payload)
        result = {"status": "PASS", "folds": args.folds, "basis": "declared participant/group/duplicate keys and ROI byte hashes"}
    else:
        result = score(args.manifest, args.checkpoint, args.fold, args.command == "evaluate", args.device)
        write_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("history", "per_label", "samples")}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
