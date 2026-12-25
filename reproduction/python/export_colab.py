"""Package MoireLab's Colab deliverables with explicit archive allowlists."""
import argparse
import gzip
import json
import shutil
import tarfile
from pathlib import Path

import pandas as pd
import torch

from colab_workflow import MODEL_FILES, sha256
from config import PROJECT_ROOT as ROOT

PACKAGE = ROOT / "colab_packages"
ARCHIVES = {
    "code": "MoireLab_Colab_Code.tar.gz",
    "real": "MoireLab_Real_V1.tar.gz",
    "synthetic": "MoireLab_Synthetic_V3.tar.gz",
    "pretrained": "MoireLab_Pretrained.tar.gz",
}
CODE_DOCUMENTS = (
    "MoireLab_Training.ipynb", "requirements_colab.txt", "README_COLAB.md",
    "changed_files.md", "unit_test_summary.txt",
)


def strongest_baseline(model):
    runs = []
    for summary in (ROOT / "outputs/deep_learning" / model).glob("*/results/training_summary.json"):
        data = json.loads(summary.read_text())
        config = json.loads((summary.parents[1] / "config.json").read_text())
        if Path(config.get("dataset_root", data.get("dataset", ""))).name != "synthetic_v3":
            continue
        path = summary.parents[1] / "checkpoints/best.pt"
        if path.is_file() and data["best_epoch"] > 0:
            runs.append((data["best_validation_psnr"], path))
    if not runs:
        raise ValueError(f"No Synthetic V3 validation checkpoint found for {model}.")
    return max(runs)[1]


def prepare_checkpoints():
    frozen = json.loads((ROOT / "outputs/hybrid_optimization/phase2/final/selected_hybrid_model.json").read_text())
    if frozen["validation_split"] != "validation" or frozen["model_name"] != "m3_v2":
        raise ValueError("Expected the validation-selected frozen M3 V2 profile.")
    hybrid = ROOT / frozen["checkpoint_path"]
    if sha256(hybrid) != frozen["checkpoint_sha256"]:
        raise ValueError("Validation-selected M3 checkpoint failed the frozen SHA-256 check.")
    experiments = pd.read_csv(ROOT / "outputs/hybrid_optimization/experiment_summary.csv")
    v3 = experiments.query("stage == 'architecture_experiments' and experiment == 'confidence_gate' and status == 'measured'")
    paths = {
        MODEL_FILES["m1"]: (strongest_baseline("m1"), "primary"),
        MODEL_FILES["m2"]: (strongest_baseline("m2"), "primary"),
        MODEL_FILES["m3_v2"]: (hybrid, "primary"),
        "m3_v1_experimental.pt": (
            ROOT / "outputs/deep_learning/m3/20261213_163953_109753/checkpoints/last.pt", "experimental",
        ),
    }
    if len(v3):
        paths["m3_v3_experimental.pt"] = (Path(v3.iloc[-1].checkpoint), "experimental")
    target = PACKAGE / "pretrained"
    target.mkdir(exist_ok=True)
    rows = []
    for filename, (path, role) in paths.items():
        if not path.exists() and role == "experimental":
            continue
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        epoch = checkpoint["epoch"]
        run = path.parents[1]
        history = pd.read_csv(run / "results/training_history.csv").set_index("epoch")
        if not history.index.is_unique or epoch not in history.index:
            raise ValueError(f"Missing validation record for {filename} epoch {epoch}.")
        score = history.loc[epoch]
        checksum = sha256(path)
        copy = target / filename
        if not copy.exists():
            shutil.copyfile(path, copy)
        if sha256(copy) != checksum:
            raise ValueError(f"Portable checkpoint differs from its source: {copy}")
        config = checkpoint["config"]
        architecture_keys = {
            "m1": ("in_channels", "features", "num_blocks"),
            "m2": ("in_channels","frequency_features","frequency_initial_bias","protect_dc_component"),
            "m3": ("in_channels","frequency_features","spatial_features","spatial_blocks","freeze_fourier"),
            "m3_v2": ("in_channels","frequency_features","v2_spatial_features","v2_spatial_blocks",
                      "max_correction","freeze_fourier","residual_guidance","adaptive_gate","dilation","learned_fusion"),
            "m3_v3": ("in_channels","frequency_features","v2_spatial_features","v2_spatial_blocks",
                      "max_correction","freeze_fourier"),
        }
        architecture = {key: config[key] for key in architecture_keys[checkpoint["model_name"]] if key in config}
        rows.append({
            "File": filename, "PortablePath": f"pretrained/{filename}", "Model": checkpoint["model_name"],
            "Role": role, "OriginalCheckpoint": str(path.relative_to(ROOT)), "Epoch": epoch,
            "ValidationPSNR": score.val_psnr, "ValidationSSIM": score.val_ssim, "SHA256": checksum,
            "Architecture_JSON": json.dumps(architecture, sort_keys=True),
            "Training_Config_JSON": json.dumps(config, sort_keys=True),
        })
    manifest = pd.DataFrame(rows)
    manifest.to_csv(PACKAGE / "checkpoint_manifest.csv", index=False)
    manifest.to_csv(target / "checkpoint_manifest.csv", index=False)
    print(manifest[["Model","Epoch","ValidationPSNR","ValidationSSIM"]].to_string(index=False), flush=True)


def list_files(folder, prefix, allowed=lambda _: True):
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Archive input contains a symlink: {path}")
        if path.is_file() and allowed(path):
            yield path, (Path(prefix) / relative).as_posix()


def verify_archive(path, expected):
    sizes = {}
    with gzip.open(path, "rb") as compressed:
        with tarfile.open(fileobj=compressed, mode="r|") as archive:
            for item in archive:
                if not item.isfile() or item.name not in expected or item.name in sizes:
                    raise ValueError(f"Unexpected archive member: {item.name}")
                sizes[item.name] = item.size
        while compressed.read(1024 * 1024):
            pass
    if sizes != expected:
        raise ValueError(f"Archive members or sizes differ: {path}")


def make_archive(part):
    if part == "pretrained":
        prepare_checkpoints()
        members = list(list_files(PACKAGE / "pretrained", "pretrained"))
    elif part in ("real", "synthetic"):
        name = "real_v1" if part == "real" else "synthetic_v3"
        marker = "integrity_report.md" if part == "real" else "metadata.csv"
        if not (ROOT / "data" / name / marker).is_file():
            raise FileNotFoundError(f"Finish {name} dataset preparation before export.")
        members = list(list_files(ROOT / "data" / name, f"data/{name}"))
    else:
        members = list(list_files(ROOT / "python", "python", lambda path: path.suffix == ".py"))
        members += [(PACKAGE / name, name) for name in CODE_DOCUMENTS]
    dest = PACKAGE / ARCHIVES[part]
    temp = dest.with_name(dest.name + ".partial")
    expected = {name: source.stat().st_size for source, name in members}
    if len(members) != len(expected) or not members:
        raise ValueError(f"Empty archive or duplicate members for {part}.")
    if dest.exists():
        verify_archive(dest, expected)
        return
    print(f"Packing {dest.name}: {len(members)} files, {sum(expected.values())} bytes uncompressed", flush=True)
    with tarfile.open(temp, "w:gz", compresslevel=1) as archive:
        for path, name in members:
            archive.add(path, name, recursive=False)
    verify_archive(temp, expected)
    temp.replace(dest)
    print(f"Verified {dest.name}: {dest.stat().st_size} bytes", flush=True)


def write_exports():
    rows = []
    for part, name in ARCHIVES.items():
        path = PACKAGE / name
        with tarfile.open(path, "r:gz") as arch:
            items = arch.getmembers()
        rows.append({
            "File": name, "Part": part, "ArchiveBytes": path.stat().st_size,
            "UnpackedBytes": sum(item.size for item in items), "Members": len(items), "SHA256": sha256(path),
        })
    pd.DataFrame(rows).to_csv(PACKAGE / "export_manifest.csv", index=False)
    (PACKAGE / "SHA256SUMS.txt").write_text("".join(f"{row['SHA256']}  {row['File']}\n" for row in rows))
    for name in ("dataset_summary.csv", "integrity_report.md"):
        shutil.copyfile(ROOT / "data/real_v1" / name, PACKAGE / name)
    print(pd.DataFrame(rows)[["File", "ArchiveBytes", "UnpackedBytes", "Members"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", choices=[*ARCHIVES, "manifest", "all"], nargs="+")
    args = parser.parse_args()
    PACKAGE.mkdir(exist_ok=True)
    parts = [*ARCHIVES, "manifest"] if "all" in args.parts else args.parts
    for part in parts:
        if part == "manifest":
            write_exports()
        else:
            make_archive(part)


if __name__ == "__main__":
    main()
