"""CUDA memory pilot, frozen evaluation, and verified official-test comparison."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from config import PROJECT_ROOT, TrainingConfig
from dataset import MoireDataset, create_dataloaders, validate_source_splits
from device import get_device, set_seed, synchronize_device
from evaluate import evaluate
from train import build_criterion, build_model, build_teacher, forward_and_loss

PRETRAINED = PROJECT_ROOT / "pretrained"
MODEL_FILES = {"m1": "m1_best.pt", "m2": "m2_best.pt", "m3_v2": "m3_v2_best.pt"}
METRIC_PROTOCOL = "RGB_float32_[0,1]_clipped_PSNR_cap120_GaussianSSIM_sigma1.5_population"


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_pretrained(directory=PRETRAINED):
    rows = pd.read_csv(directory / "checkpoint_manifest.csv")
    for row in rows.itertuples():
        path = directory / row.File
        if sha256(path) != row.SHA256:
            raise ValueError(f"Checkpoint checksum mismatch: {row.File}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["model_name"] != row.Model or checkpoint["epoch"] != row.Epoch:
            raise ValueError(f"Checkpoint metadata mismatch: {row.File}")
    if not set(MODEL_FILES.values()) <= set(rows.File):
        raise ValueError("Primary pretrained checkpoints are incomplete.")
    return rows


def dataset_fingerprint(dataset):
    digest = hashlib.sha256()
    digest.update(sha256(dataset.metadata_path).encode())
    for image_id in sorted(dataset.metadata.ID):
        for collection in (dataset.clean_files, dataset.corrupted_files):
            digest.update(image_id.encode())
            digest.update(sha256(collection[image_id]).encode())
    return digest.hexdigest()


def decoded_fingerprint(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return hashlib.sha256(f"{rgb.size}|RGB|".encode() + rgb.tobytes()).hexdigest()


def validate_official_test(root, marker, local_real=None):
    """Require a provenance record bound to exact test metadata and PNG payloads."""
    marker = json.loads(Path(marker).read_text())
    if marker.get("dataset") != "FHDMi" or marker.get("split") != "test" or not marker.get("official_source"):
        raise ValueError("An explicit documented official FHDMi test source is required.")
    test = MoireDataset(root=root, split="test", augment=False)
    validate_source_splits(root, require_train_validation=False)
    fingerprint = dataset_fingerprint(test)
    if marker.get("dataset_sha256") != fingerprint:
        raise ValueError("Declared official test provenance does not match the test payload.")
    if local_real:
        validate_source_splits(local_real)
        test_ids = set(test.metadata.ID)
        test_sources = set(test.metadata.SceneID) if "SceneID" in test.metadata else set(test.metadata.SourceID)
        test_clean = {decoded_fingerprint(path) for path in test.clean_files.values()}
        for split in ("train", "validation"):
            local = MoireDataset(root=local_real, split=split)
            if test_ids & set(local.metadata.ID):
                raise ValueError("Test IDs overlap the local pilot.")
            local_sources = set(local.metadata.SceneID) if "SceneID" in local.metadata else set(local.metadata.SourceID)
            if test_sources & local_sources or any(
                decoded_fingerprint(path) in test_clean for path in local.clean_files.values()
            ):
                raise ValueError("Test source groups or clean file hashes overlap the local pilot.")
    return fingerprint


def attach_classical(csv_path, protocol_path, fingerprint, measurements, output):
    protocol = json.loads(Path(protocol_path).read_text())
    if (protocol.get("dataset_sha256"), protocol.get("metric_protocol")) != (fingerprint, METRIC_PROTOCOL):
        raise ValueError("Classical results use a different dataset or metric protocol.")
    classic = pd.read_csv(csv_path, dtype={"id": str})
    expected = {"Fast V1", "Global V6"}
    if not set(classic.model) <= expected or not len(classic):
        raise ValueError("Expected per-image Fast V1 and/or Global V6 rows.")
    if classic.duplicated(["id", "model"]).any():
        raise ValueError("Duplicate classical test row.")
    identity = measurements.query("model == 'Identity'").set_index("id")
    checked = []
    for name, group in classic.groupby("model"):
        indexed = group.set_index("id")
        if set(indexed.index) != set(identity.index):
            raise ValueError(f"Sample ID mismatch: {name}")
        indexed = indexed.loc[identity.index]
        for column in ("input_psnr", "input_ssim", "input_mse"):
            if not np.allclose(indexed[column], identity[column], atol=1e-5, rtol=0):
                raise ValueError(f"Input metric mismatch: {name}/{column}")
        if not np.isfinite(indexed[["output_psnr", "output_ssim", "output_mse"]].to_numpy()).all():
            raise ValueError(f"Non-finite classical metric: {name}")
        checked.append({
            "model": name, "pairs": len(group), "psnr": indexed.output_psnr.mean(),
            "ssim": indexed.output_ssim.mean(), "mse": indexed.output_mse.mean(),
            "delta_psnr": (indexed.output_psnr - indexed.input_psnr).mean(),
        })
    dl = pd.read_csv(output / "model_summary.csv")[["model", "pairs", "psnr", "ssim", "mse", "delta_psnr"]]
    pd.concat([dl, pd.DataFrame(checked)], ignore_index=True).to_csv(output / "combined_official_summary.csv", index=False)


def memory_pilot(root, output):
    device = get_device("cuda")
    set_seed(42)
    dataset = MoireDataset(root, split="train")
    rows = []
    for name in MODEL_FILES:
        config = TrainingConfig(
            model_name=name, init_checkpoint=PRETRAINED / MODEL_FILES[name],
            pretrained_m2=PRETRAINED / MODEL_FILES["m2"], freeze_fourier=name != "m3_v2",
            log_mse_weight=.02 if name == "m3_v2" else 0,
            preservation_weight=.05 if name == "m3_v2" else 0,
        )
        for size in (1, 2, 4, 8):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            row = {"model": name, "batch_size": size, "dtype": "float32",
                   "regime": "joint + fixed teacher" if name == "m3_v2" else "train"}
            try:
                model = build_model(config).to(device).train()
                criterion = build_criterion(config).to(device)
                teacher = build_teacher(config, device) if config.preservation_weight else None
                batch = next(iter(DataLoader(dataset, batch_size=size)))
                x, y = (batch[key].to(device) for key in ("corrupted", "clean"))
                if len(x) != size:
                    raise ValueError("Pilot dataset does not have enough samples.")
                _, loss, _ = forward_and_loss(model, x, y, criterion, config, teacher)
                loss.backward()
                optimizer = torch.optim.Adam(p for p in model.parameters() if p.requires_grad)
                optimizer.step()
                synchronize_device(device)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Non-finite pilot loss.")
                row.update(status="ok", peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                           device_total_bytes=torch.cuda.get_device_properties(device).total_memory)
            except torch.OutOfMemoryError as error:
                row.update(status="oom", detail=str(error))
            finally:
                model = criterion = teacher = batch = x = y = loss = optimizer = _ = None
                torch.cuda.empty_cache()
            rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(rows)
    data.to_csv(output, index=False)
    print(data.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("verify")
    check.add_argument("--dataset-root", type=Path, required=True)
    pilot = sub.add_parser("memory")
    pilot.add_argument("--dataset-root", type=Path, required=True)
    pilot.add_argument("--output", type=Path, required=True)
    for action in ("zero-shot", "official-test"):
        spec = sub.add_parser(action)
        spec.add_argument("--dataset-root", type=Path, required=True)
        spec.add_argument("--output", type=Path, required=True)
        spec.add_argument("--batch-size", type=int, default=2)
        spec.add_argument("--device", default="cuda")
        if action == "official-test":
            for name in MODEL_FILES:
                spec.add_argument(f"--{name.replace('_','-')}", type=Path, required=True)
            spec.add_argument("--official-marker", type=Path, required=True)
            spec.add_argument("--local-real", type=Path, required=True)
            spec.add_argument("--classical-csv", type=Path)
            spec.add_argument("--classical-protocol", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        print(validate_source_splits(args.dataset_root))
        for split, loader in create_dataloaders(root=args.dataset_root, batch_size=2, augment=False).items():
            print(split, len(loader.dataset), tuple(next(iter(loader))["clean"].shape))
        print(verify_pretrained()[["File", "Epoch", "ValidationPSNR", "ValidationSSIM"]].to_string(index=False))
    elif args.action == "memory":
        memory_pilot(args.dataset_root, args.output)
    else:
        set_seed(42)
        labels = {"m1": "M1", "m2": "M2 Final", "m3_v2": "M3 V2"}
        if args.action == "zero-shot":
            verify_pretrained()
            split = "validation"
            paths = {labels[name]: PRETRAINED / filename for name, filename in MODEL_FILES.items()}
        else:
            split = "test"
            if bool(args.classical_csv) != bool(args.classical_protocol):
                parser.error("An optional classical CSV and its protocol record must be supplied together.")
            fingerprint = validate_official_test(args.dataset_root, args.official_marker, args.local_real)
            paths = {labels[name]: getattr(args, name) for name in MODEL_FILES}
            for name in MODEL_FILES:
                saved = torch.load(getattr(args, name), map_location="cpu", weights_only=True)
                if saved["model_name"] != name:
                    raise ValueError(f"Checkpoint has the wrong architecture: {name}")
        frame, _ = evaluate(paths, args.output, get_device(args.device), batch_size=args.batch_size,
                            split=split, dataset_root=args.dataset_root)
        if split == "test":
            (args.output / "test_protocol.json").write_text(json.dumps(
                {"dataset_sha256": fingerprint, "metric_protocol": METRIC_PROTOCOL,
                 "checkpoint_sha256": {label: sha256(path) for label, path in paths.items()}},
                indent=2) + "\n")
            if args.classical_csv:
                attach_classical(args.classical_csv, args.classical_protocol, fingerprint, frame, args.output)


if __name__ == "__main__":
    main()
