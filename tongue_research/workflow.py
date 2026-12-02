# SPDX-License-Identifier: AGPL-3.0-only
"""Portable adaptation of the local eighteen-target ConvNeXt research workflow.

See SOURCE_PROVENANCE.json for source identities and changes. Inputs are
explicitly prepared ROIs or fixed features; raw-photo detection is separate.
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score
import torch
from torch import nn
import torchvision
from torchvision import transforms
from torchvision.models import convnext_tiny

from .losses import masked_bce, weighted_masked_asl, positive_weights

LABELS = [v["id"] for v in json.loads(Path(__file__).with_name("labels18.json").read_text(encoding="utf-8"))]
LINK_FIELDS = ("id", "group_id", "participant_id", "duplicate_group", "content_sha256")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=True, allow_nan=False)


def linkage_keys(sample):
    # Shared, globally namespaced IDs join visits and duplicates across datasets.
    return {field + ":" + str(sample[field]) for field in LINK_FIELDS if sample.get(field)}


def linkage_hashes(samples):
    return {hashlib.sha256(key.encode()).hexdigest() for row in samples for key in linkage_keys(row)}


def validate_folds(samples):
    seen = {}
    for row in samples:
        if type(row.get("fold")) is not int or row["fold"] < 1:
            raise ValueError("Every sample needs a positive integer fold")
        for key in linkage_keys(row):
            if key in seen and seen[key] != row["fold"]:
                raise ValueError("Linked participant, group or duplicate crosses folds")
            seen[key] = row["fold"]


def assign_folds(samples, count=5, seed=20261024):
    """Join all declared linkage keys, then balance components without labels."""
    if count < 2:
        raise ValueError("At least two folds are required")
    parents = list(range(len(samples)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    owners = {}
    for i, row in enumerate(samples):
        for key in linkage_keys(row):
            if key in owners:
                parents[find(i)] = find(owners[key])
            owners[key] = i
    groups = {}
    for i in range(len(samples)):
        groups.setdefault(find(i), []).append(i)
    if len(groups) < count:
        raise ValueError("Fewer independent linkage components than requested folds")
    components = list(groups.values())
    random.Random(seed).shuffle(components)
    components.sort(key=len, reverse=True)
    sizes = [0] * count
    output = [dict(row) for row in samples]
    for group in components:
        fold = min(range(count), key=lambda j: sizes[j])
        for i in group:
            output[i]["fold"] = fold + 1
        sizes[fold] += len(group)
    validate_folds(output)
    return output


def load_manifest(path, require_targets=True, require_folds=True):
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if payload.get("schema_version") != 1 or payload.get("labels") != LABELS:
        raise ValueError("Schema version or ordered eighteen-target ontology mismatch")
    kind = payload.get("input_kind")
    rows = payload.get("samples")
    if kind not in ("features", "roi_images") or not isinstance(rows, list) or not rows:
        raise ValueError("Nonempty feature or ROI manifest required")
    if kind == "roi_images" and payload.get("preprocessing") != "prepared_roi_white_pad_v1":
        raise ValueError("ROI preprocessing declaration required")
    if kind == "features" and (not isinstance(payload.get("feature_extractor_id"), str) or not payload["feature_extractor_id"].strip()):
        raise ValueError("Stable feature extractor identity required")
    ids, dimension = set(), None
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in ids:
            raise ValueError("Sample IDs must be nonempty and unique")
        ids.add(row["id"])
        if not isinstance(row.get("group_id"), str) or not row["group_id"]:
            raise ValueError("Every sample requires a grouping identifier")
        target = row.get("targets", [None] * len(LABELS))
        if len(target) != len(LABELS) or any(v is not None and (type(v) is not int or v not in (0, 1)) for v in target):
            raise ValueError("Targets must be integers zero/one or explicit null; blanks are invalid")
        if require_targets and "targets" not in row:
            raise ValueError("Training and evaluation require explicit target arrays")
        row["targets"] = target
        if kind == "features":
            values = np.asarray(row.get("features"), dtype=np.float32)
            if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
                raise ValueError("Finite nonempty feature vector required")
            if dimension is not None and len(values) != dimension:
                raise ValueError("Feature dimension mismatch")
            dimension = len(values)
        else:
            relative = Path(row.get("image", ""))
            root = path.resolve().parent
            actual = (root / relative).resolve()
            if relative.is_absolute() or not actual.is_relative_to(root) or not actual.is_file():
                raise ValueError("Image must be a relative file contained in the manifest directory")
            actual_hash = digest(actual)
            if row.get("content_sha256") and row["content_sha256"] != actual_hash:
                raise ValueError("Image content hash mismatch")
            row["content_sha256"] = actual_hash
    if require_folds:
        validate_folds(rows)
    return payload


def targets(rows):
    y = np.asarray([[0 if v is None else v for v in row["targets"]] for row in rows], dtype=np.float32)
    mask = np.asarray([[v is not None for v in row["targets"]] for row in rows], dtype=bool)
    return y, mask


def make_model(kind, dimension, initializer=None):
    if kind == "features":
        if initializer:
            raise ValueError("ImageNet initializer is only valid for ROI ConvNeXt inputs")
        return nn.Linear(dimension, len(LABELS))
    net = convnext_tiny(weights=None)
    if initializer:
        net.load_state_dict(torch.load(initializer, map_location="cpu", weights_only=True), strict=True)
    net.classifier[2] = nn.Linear(net.classifier[2].in_features, len(LABELS))
    return net


def set_mode(net, kind, adapt):
    net.eval()
    if kind == "features":
        net.train()
        return
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(name.startswith("classifier.") or (adapt and name.startswith(("features.6.", "features.7."))))
    net.classifier.train()
    if adapt:
        net.features[6].train()
        net.features[7].train()


def batch_inputs(rows, payload, root, config, training=False):
    if payload["input_kind"] == "features":
        values = np.asarray([row["features"] for row in rows], dtype=np.float32)
        mean, scale = np.asarray(config["mean"]), np.asarray(config["scale"])
        dimension = config["feature_dimension"]
        if (values.ndim != 2 or values.shape[1] != dimension or mean.shape != (dimension,)
                or scale.shape != (dimension,) or not np.isfinite(mean).all()
                or not np.isfinite(scale).all() or np.any(scale <= 0)):
            raise ValueError("Feature dimension or saved scaling contract mismatch")
        return torch.tensor((values - mean) / scale, dtype=torch.float32)
    augment = ([transforms.RandomHorizontalFlip(), transforms.RandomRotation(8, fill=(124, 116, 104))] if training else [])
    operation = transforms.Compose(augment + [transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    images = []
    for row in rows:
        with Image.open(root / row["image"]) as source:
            if source.width * source.height > 25_000_000 or min(source.size) < 16:
                raise ValueError("ROI dimensions outside supported limits")
            rgba = ImageOps.exif_transpose(source).convert("RGBA")
            white = Image.new("RGBA", rgba.size, "white")
            image = Image.alpha_composite(white, rgba).convert("RGB")
            image = ImageOps.pad(image, (config["image_size"],) * 2, method=Image.Resampling.BILINEAR, color="white")
            images.append(operation(image))
    return torch.stack(images)


@torch.inference_mode()
def predict(net, rows, payload, root, config, device):
    net.eval()
    scores = []
    for start in range(0, len(rows), config["batch_size"]):
        x = batch_inputs(rows[start:start + config["batch_size"]], payload, root, config)
        scores.append(net(x.to(device)).sigmoid().cpu().numpy())
    value = np.concatenate(scores)
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite model scores")
    return value


def metrics(rows, scores, threshold=.45, supported=None):
    y, mask = targets(rows)
    if scores.shape != y.shape or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid score matrix")
    if supported is not None:
        mask &= np.asarray(supported, dtype=bool)[None, :]
    table, totals = [], np.zeros(4, dtype=int)
    for j, label in enumerate(LABELS):
        a, p = y[mask[:, j], j], scores[mask[:, j], j] >= threshold
        tp, fp, fn, tn = [int(v) for v in ((a * p).sum(), ((1-a) * p).sum(), (a * ~p).sum(), ((1-a) * ~p).sum())]
        totals += (tp, fp, fn, tn)
        denominator = 2 * tp + fp + fn
        f1 = (2 * tp / denominator if denominator else 0.) if len(a) else None
        ap = float(average_precision_score(a, scores[mask[:, j], j])) if a.sum() else None
        table.append({"id": label, "n_observed": len(a), "positive": int(a.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "f1": f1, "average_precision": ap})
    f1s = [r["f1"] for r in table if r["f1"] is not None]
    aps = [r["average_precision"] for r in table if r["average_precision"] is not None]
    tp, fp, fn, _ = totals
    return {"n": len(rows), "threshold": threshold, "observed_cells": int(mask.sum()),
            "macro_f1": float(np.mean(f1s)) if f1s else None,
            "micro_f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else (0. if mask.any() else None),
            "macro_ap": float(np.mean(aps)) if aps else None, "macro_f1_labels": len(f1s), "macro_ap_labels": len(aps), "per_label": table}


def fit(manifest, output, config, heldout_fold=None, initializer=None, initial_checkpoint=None):
    payload = load_manifest(manifest)
    root = Path(manifest).resolve().parent
    rows = payload["samples"]
    train = [row for row in rows if row["fold"] != heldout_fold]
    heldout = [row for row in rows if row["fold"] == heldout_fold]
    if not train or (heldout_fold is not None and not heldout):
        raise ValueError("Requested split is empty")
    y, mask = targets(train)
    if not mask.any():
        raise ValueError("Training has no observed target")
    if config["epochs"] < 1 or config["batch_size"] < 1 or not 0 < config["threshold"] < 1 or config["image_size"] < 32:
        raise ValueError("Invalid training configuration")
    if config["head_lr"] <= 0 or config["stage_lr"] <= 0 or config["weight_decay"] < 0 or config["warmup_epochs"] < 0:
        raise ValueError("Invalid optimizer configuration")
    output = Path(output)
    if output.exists():
        raise FileExistsError("Run directory already exists")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    kind = payload["input_kind"]
    config = dict(config)
    dimension = len(train[0]["features"]) if kind == "features" else 0
    config["feature_dimension"] = dimension
    config["feature_extractor_id"] = payload.get("feature_extractor_id")
    if kind == "features":
        x = np.asarray([row["features"] for row in train], dtype=np.float32)
        config["mean"], config["scale"] = x.mean(0).tolist(), np.maximum(x.std(0), 1e-6).tolist()
    net = make_model(kind, dimension, initializer)
    inherited_hashes, inherited_counts = set(), np.zeros(len(LABELS), dtype=int)
    if initial_checkpoint:
        if initializer:
            raise ValueError("Choose one initializer")
        prior = read_checkpoint(initial_checkpoint)
        if prior["input_kind"] != kind or prior["config"]["feature_dimension"] != dimension:
            raise ValueError("Initializer input contract differs")
        if kind == "features":
            if prior["config"]["feature_extractor_id"] != config["feature_extractor_id"]:
                raise ValueError("Feature extractor mismatch")
            for key in ("mean", "scale"):
                config[key] = prior["config"][key]
        inherited_hashes = set(prior["training_linkage_hashes"])
        if inherited_hashes & linkage_hashes(heldout):
            raise ValueError("Initializer already exposed to held-out linkage")
        inherited_counts = np.asarray(prior["observed_per_label"])
        net.load_state_dict(prior["state_dict"], strict=True)
    device = torch.device(config["device"])
    net.to(device)
    head = net if kind == "features" else net.classifier[2]
    unknown = torch.tensor(np.flatnonzero(mask.sum(0) == 0), device=device)
    old_weight, old_bias = head.weight[unknown].detach().clone(), head.bias[unknown].detach().clone()
    parameters = [{"params": net.parameters(), "lr": config["head_lr"]}] if kind == "features" else [
        {"params": net.classifier.parameters(), "lr": config["head_lr"]},
        {"params": list(net.features[6].parameters()) + list(net.features[7].parameters()), "lr": config["stage_lr"]}]
    optimizer = torch.optim.AdamW(parameters, weight_decay=config["weight_decay"])
    weights = torch.tensor(positive_weights(y, mask), device=device)
    loss_fn = masked_bce if config["loss"] == "bce" else weighted_masked_asl
    history, generator = [], np.random.default_rng(config["seed"])
    for epoch in range(config["epochs"]):
        adapt = not config["freeze_features"] and epoch >= config["warmup_epochs"]
        set_mode(net, kind, adapt)
        total, observed = 0., 0
        for indices in np.array_split(generator.permutation(len(train)), max(1, int(np.ceil(len(train) / config["batch_size"])))):
            batch = [train[i] for i in indices]
            x = batch_inputs(batch, payload, root, config, training=True).to(device)
            target, observation = targets(batch)
            count = int(observation.sum())
            if not count:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(x), torch.tensor(target, device=device), torch.tensor(observation, device=device), weights)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
                raise RuntimeError("Nonfinite training gradient")
            optimizer.step()
            # AdamW decays even zero-gradient rows: restore wholly unobserved heads.
            with torch.no_grad():
                head.weight[unknown], head.bias[unknown] = old_weight, old_bias
            total, observed = total + float(loss.detach()) * count, observed + count
        history.append({"epoch": epoch + 1, "training_loss": total / observed, "observed_cells": observed, "adapt_final_stage": adapt and kind == "roi_images"})
    supported = mask.sum(0) + inherited_counts
    state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    checkpoint = {"schema_version": 1, "labels": LABELS, "input_kind": kind, "config": config, "state_dict": state,
                  "observed_per_label": supported.tolist(), "training_linkage_hashes": sorted(linkage_hashes(train) | inherited_hashes),
                  "manifest_sha256": digest(manifest), "initializer_sha256": digest(initial_checkpoint or initializer) if initial_checkpoint or initializer else None,
                  "preprocessing": payload.get("preprocessing"), "interpretation": "new_portable_research_fit"}
    reloaded = make_model(kind, dimension).to(device)
    reloaded.load_state_dict(state, strict=True)
    probe_rows = heldout or train
    before = predict(net, probe_rows, payload, root, config, device)
    after = predict(reloaded, probe_rows, payload, root, config, device)
    if not np.array_equal(before, after):
        raise AssertionError("Checkpoint reconstruction changed predictions")
    output.mkdir(parents=True)
    with (output / "model.pt").open("xb") as stream:
        torch.save(checkpoint, stream)
    report = {"interpretation": "heldout_fold_development" if heldout else "training_fit_only",
              "heldout_fold": heldout_fold, "training_records": len(train), "history": history,
              "positive_weights": weights.cpu().tolist(), "observed_training_per_label": mask.sum(0).tolist(),
              "unobserved_head_rows_preserved": unknown.cpu().tolist(), "checkpoint_reload_max_difference": 0.,
              "metrics": metrics(probe_rows, after, config["threshold"], supported > 0),
              "environment": {"python": platform.python_version(), "torch": str(torch.__version__), "torchvision": str(torchvision.__version__), "numpy": np.__version__, "device": str(device)},
              "manifest_sha256": digest(manifest), "checkpoint_sha256": digest(output / "model.pt"), "config": config}
    write_json(output / "report.json", report)
    return report


def read_checkpoint(path):
    result = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(result, dict) or result.get("schema_version") != 1 or result.get("labels") != LABELS or result.get("input_kind") not in ("features", "roi_images"):
        raise ValueError("Incompatible research checkpoint")
    counts = result.get("observed_per_label")
    if not isinstance(counts, list) or len(counts) != len(LABELS) or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Checkpoint requires eighteen nonnegative observed counts")
    config = result.get("config")
    if not isinstance(config, dict) or type(config.get("batch_size")) is not int or config["batch_size"] < 1:
        raise ValueError("Invalid checkpoint batch configuration")
    if type(config.get("threshold")) not in (int, float) or not 0 < config["threshold"] < 1:
        raise ValueError("Invalid checkpoint threshold")
    dimension = config.get("feature_dimension")
    if type(dimension) is not int or dimension < 0:
        raise ValueError("Invalid checkpoint feature dimension")
    if result["input_kind"] == "features":
        mean, scale = np.asarray(config.get("mean")), np.asarray(config.get("scale"))
        if dimension == 0 or mean.shape != (dimension,) or scale.shape != (dimension,):
            raise ValueError("Checkpoint feature scaling dimension mismatch")
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Invalid checkpoint feature scaling")
    return result


def score(manifest, checkpoint, fold=None, evaluate=False, device="cpu"):
    payload = load_manifest(manifest, require_targets=evaluate, require_folds=fold is not None)
    saved = read_checkpoint(checkpoint)
    if payload["input_kind"] != saved["input_kind"] or payload.get("preprocessing") != saved.get("preprocessing"):
        raise ValueError("Input preprocessing contract differs from checkpoint")
    config = saved["config"]
    if payload["input_kind"] == "features" and payload["feature_extractor_id"] != config["feature_extractor_id"]:
        raise ValueError("Feature extractor mismatch")
    rows = [r for r in payload["samples"] if fold is None or r["fold"] == fold]
    if not rows:
        raise ValueError("No selected samples")
    if evaluate and set(saved["training_linkage_hashes"]) & linkage_hashes(rows):
        raise ValueError("Evaluation overlaps training or initializer linkage")
    net = make_model(saved["input_kind"], config["feature_dimension"]).to(device)
    net.load_state_dict(saved["state_dict"], strict=True)
    values = predict(net, rows, payload, Path(manifest).resolve().parent, config, torch.device(device))
    supported = np.asarray(saved["observed_per_label"]) > 0
    if evaluate:
        result = metrics(rows, values, config["threshold"], supported)
        result["interpretation"] = "disjoint_declared_linkage_evaluation; external_status_requires_provenance_review"
        return result
    return {"labels": LABELS, "threshold": config["threshold"], "samples": [
        {"id": row["id"], "scores": [float(v) if ok else None for v, ok in zip(p, supported)],
         "positive": [bool(v >= config["threshold"]) if ok else None for v, ok in zip(p, supported)]}
        for row, p in zip(rows, values)]}
