"""Generate the checked-in portable Colab workflow without executing cells."""
import ast
import json
from pathlib import Path

from config import PROJECT_ROOT

ROOT = PROJECT_ROOT
cells = []


def md(source):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source.strip().splitlines(keepends=True)})


def code(source):
    source = source.strip() + "\n"
    ast.parse(source)
    cells.append({"cell_type": "code", "metadata": {}, "source": source.splitlines(keepends=True),
                  "outputs": [], "execution_count": None})


md("""
# MoireLab · FHDMi Real V1 and Colab CUDA

Run the numbered cells in order. The CUDA tests run on a real Colab GPU. The selection flags of the training and evaluation cells are off at the start. Pilot validation results are not used as an official FHDMi test measurement.

Upload the four archives, SHA256SUMS.txt, export_manifest.csv and requirements_colab.txt to My Drive → MoireLab → packages. Open the notebook in Colab. For GPU assignment and versions see the [Colab runtime documentation](https://research.google.com/colaboratory/runtime-version-faq.html).
""")
md("## 1. GPU and VRAM")
code(r'''
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, tarfile, tempfile
from datetime import datetime, timezone
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Choose a GPU in the Colab runtime type and run this cell again.")
gpu = torch.cuda.get_device_properties(0)
print(f"{gpu.name} | VRAM {gpu.total_memory / 2**30:.2f} GiB | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
print("Python", sys.version.split()[0])
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
''')
md("## 2. Persistent Drive directory")
code(r'''
from google.colab import drive
drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/MoireLab")
PACKAGES = DRIVE / "packages"
RUNS = DRIVE / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
ROOT = Path("/content/MoireLab")
LOCAL_ARCHIVES = Path("/content/.moirelab_archives")
ROOT.mkdir(exist_ok=True)
LOCAL_ARCHIVES.mkdir(exist_ok=True)
''')
md("## 3. Disk space and archive inventory")
code(r'''
import csv

ARCHIVES = {
    "MoireLab_Colab_Code.tar.gz": "code",
    "MoireLab_Real_V1.tar.gz": "real",
    "MoireLab_Synthetic_V3.tar.gz": "synthetic",
    "MoireLab_Pretrained.tar.gz": "pretrained",
}
with (PACKAGES / "export_manifest.csv").open() as handle:
    manifest = {row["File"]: row for row in csv.DictReader(handle)}
if set(manifest) != set(ARCHIVES):
    raise ValueError("The manifest must contain the four expected archives.")
pending = [name for name in ARCHIVES if not (ROOT / f".verified_{ARCHIVES[name]}.json").exists()]
required = sum(int(manifest[name]["UnpackedBytes"]) for name in pending)
required += sum(int(manifest[name]["ArchiveBytes"]) for name in pending if not (LOCAL_ARCHIVES / name).exists())
required += 2**30
free = shutil.disk_usage("/content").free
print(f"Required {required/2**30:.2f} GiB | Free {free/2**30:.2f} GiB")
if required > free:
    raise RuntimeError("Not enough space on the local Colab disk.")
''')
md("## 4. Dependencies. The preinstalled CUDA PyTorch is kept")
code(r'''
import torchvision
from torchvision.transforms.functional import to_tensor

before = (torch.__version__, torchvision.__version__)
subprocess.run([sys.executable, "-m", "pip", "install", "-r",
                str(PACKAGES / "requirements_colab.txt")], check=True)
probe = subprocess.check_output([sys.executable, "-c",
    "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"],
    text=True).strip().split()
if probe[:2] != list(before) or probe[-1] != "True":
    raise RuntimeError("The CUDA PyTorch/Torchvision install changed or CUDA access was lost.")
print("PyTorch / torchvision CUDA:", " ".join(probe))
''')
md("## 5. Local copy from Drive and SHA-256 verification")
code(r'''
def digest(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

checksums = dict(reversed(line.split(maxsplit=1)) for line in
                 (PACKAGES / "SHA256SUMS.txt").read_text().splitlines() if line.strip())
if set(checksums) != set(ARCHIVES):
    raise ValueError("SHA256SUMS.txt must list the four archives.")
for name, kind in ARCHIVES.items():
    if len(checksums[name]) != 64 or manifest[name]["SHA256"] != checksums[name]:
        raise ValueError(f"SHA manifest mismatch: {name}")
    marker = ROOT / f".verified_{kind}.json"
    if marker.exists():
        if json.loads(marker.read_text())["sha256"] != checksums[name]:
            raise ValueError(f"This Colab working directory contains another archive version: {name}")
        print("Already verified", name)
        continue
    local = LOCAL_ARCHIVES / name
    if not local.exists() or digest(local) != checksums[name]:
        temporary = local.with_suffix(".partial")
        shutil.copyfile(PACKAGES / name, temporary)
        if digest(temporary) != checksums[name]:
            temporary.unlink()
            raise ValueError(f"Archive checksum mismatch: {name}")
        temporary.replace(local)
    print("SHA-256 verified", name)
''')
md("## 6. Extract the archives to the local /content/MoireLab directory")
code(r'''
from pathlib import PurePosixPath

def write_json(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2) + "\n")
    tmp.replace(path)

for name, kind in ARCHIVES.items():
    marker = ROOT / f".verified_{kind}.json"
    if marker.exists() and json.loads(marker.read_text())["sha256"] == checksums[name]:
        continue
    local = LOCAL_ARCHIVES / name
    with tempfile.TemporaryDirectory(prefix="moirelab-", dir="/content") as directory:
        staging = Path(directory)
        with tarfile.open(local, "r:gz") as archive:
            members = archive.getmembers()
            if len(members) != int(manifest[name]["Members"]):
                raise ValueError(f"Member count mismatch: {name}")
            seen = set()
            for member in members:
                member_path = PurePosixPath(member.name)
                if (not member.isfile() or member_path.is_absolute() or ".." in member_path.parts
                    or not member_path.parts or member_path in seen):
                    raise ValueError(f"Unsafe or duplicate archive entry: {member.name}")
                seen.add(member_path)
            archive.extractall(staging, members=members, filter="data")
        for member in sorted(seen):
            source, destination = staging / member, ROOT / member
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)
        write_json(marker, {"sha256": checksums[name], "members": len(seen)})
    local.unlink()
    print("Extracted", name)

os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "python"))
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "python"), "PYTHONDONTWRITEBYTECODE": "1",
       "TQDM_DISABLE": "1", "MPLCONFIGDIR": "/content/.moirelab-mpl"}
PYTHON = sys.executable
REAL = ROOT / "data/real_v1"
PRE = ROOT / "pretrained"
def run(args):
    subprocess.run([PYTHON, *map(str, args)], cwd=ROOT, env=ENV, check=True)
''')
md("## 7. Dataset integrity and loader")
code(r'''
from dataset import MoireDataset, validate_source_splits
import pandas as pd

for dataset in (REAL, ROOT / "data/synthetic_v3"):
    for split, counts in validate_source_splits(dataset).items():
        data = MoireDataset(dataset, split=split)
        sample = data[0]
        print(dataset.name, split, counts, tuple(sample["corrupted"].shape))
display(pd.read_csv(REAL / "dataset_summary.csv"))
''')
md("## 8. CUDA model, loader, metric and save/resume tests")
code(r'''
run(["-m", "pytest", "-q", "-p", "no:cacheprovider", "python/tests/test_colab_cuda.py",
     "-k", "not fft_ifft_and_gradient"])
''')
md("## 9. Custom FFT, IFFT and gradient numerical tests")
code(r'''
run(["-m", "pytest", "-q", "-p", "no:cacheprovider", "python/tests/test_colab_cuda.py",
     "-k", "fft_ifft_and_gradient"])
''')
md("## 10. Pretrained checkpoint verification")
code(r'''
from colab_workflow import verify_pretrained

display(verify_pretrained(PRE)[["File", "Model", "Role", "Epoch", "ValidationPSNR", "ValidationSSIM", "SHA256"]])
''')
md("## 11. Batch 1/2/4/8 CUDA memory pilot")
code(r'''
def tag():
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")

memory_csv = RUNS / f"cuda_memory_{tag()}.csv"
run(["python/colab_workflow.py", "memory", "--dataset-root", REAL, "--output", memory_csv])
memory = pd.read_csv(memory_csv)
display(memory)
ok = memory[(memory.status == "ok") & (memory.peak_reserved_bytes <= .8 * memory.device_total_bytes)]
supported = [int(size) for size, rows in ok.groupby("batch_size") if rows.model.nunique() == 3]
if not supported:
    raise RuntimeError("No shared batch size leaves VRAM headroom for all three models.")
BATCH = max(supported)
EPOCHS = 20
PATIENCE = 7
print(f"Suggested shared batch {BATCH}. BATCH, EPOCHS and PATIENCE can be edited.")
''')
md("## 12. Experiment A · Synthetic-to-Real zero-shot")
code(r'''
RUN_ZERO_SHOT = False
if RUN_ZERO_SHOT:
    directory = RUNS / f"A_zero_shot_validation_{tag()}"
    run(["python/colab_workflow.py", "zero-shot", "--dataset-root", REAL,
         "--batch-size", BATCH, "--output", directory, "--device", "cuda"])
    display(pd.read_csv(directory / "model_summary.csv"))
''')
md("## 13. CLI helpers and a one-epoch CUDA smoke training")
code(r'''
REGISTRY = RUNS / "colab_runs.json"

def registry():
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}

def record(label, job, model):
    entries = registry()
    entries[label] = {"job": str(job), "model": model}
    write_json(REGISTRY, entries)

def latest_job(label):
    return Path(registry()[label]["job"])

def locate(job, name):
    model = json.loads((job / "command.json").read_text())[2]
    runs = list((job / model).iterdir())
    if len(runs) != 1:
        raise ValueError(f"Expected a single run folder: {job / model}")
    return runs[0] / "checkpoints" / name

def best(label, trained=False):
    path = locate(latest_job(label), "best_trained.pt" if trained else "best.pt")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path

def train_cli(label, model, lr, extra=(), root=REAL, epochs=None, batch=None):
    job = RUNS / label / tag()
    job.mkdir(parents=True, exist_ok=False)
    args = ["python/train.py", "--model", model, "--dataset-root", str(root),
            "--output-root", str(job), "--device", "cuda", "--seed", "42",
            "--batch-size", str(BATCH if batch is None else batch),
            "--epochs", str(EPOCHS if epochs is None else epochs), "--lr", str(lr),
            "--patience", str(PATIENCE), "--gradient-clip", "1", "--plateau-scheduler",
            *map(str, extra)]
    write_json(job / "command.json", args)
    record(label, job, model)
    print("Persistent run folder", job, flush=True)
    run(args)
    return best(label)

def make_smoke_subset():
    folder = ROOT / "data/real_smoke"
    for split in ("train", "validation"):
        subset = pd.read_csv(REAL / split / "metadata.csv", dtype={"ID":str,"SourceID":str})
        subset = subset.drop_duplicates("SourceID").head(16)
        for part in ("clean", "corrupted"):
            (folder / split / part).mkdir(parents=True, exist_ok=True)
            for image_id in subset.ID:
                link = folder / split / part / f"{image_id}.png"
                actual = REAL / split / part / link.name
                if not link.exists():
                    link.symlink_to(actual)
        subset.to_csv(folder / split / "metadata.csv", index=False)
    return folder

RUN_CUDA_SMOKE_TRAIN = False
if RUN_CUDA_SMOKE_TRAIN:
    train_cli("Smoke_M1", "m1", 3e-4, root=make_smoke_subset(), epochs=1, batch=2)
''')
md("### Experiment B1 · M1 real-only. Random initialisation")
code(r'''
RUN_B_M1 = False
if RUN_B_M1:
    train_cli("B_M1_real", "m1", 3e-4)
''')
md("### Experiment B2 · M2 real-only. Random initialisation")
code(r'''
RUN_B_M2 = False
if RUN_B_M2:
    train_cli("B_M2_real", "m2", 3e-4)
''')
md("### Experiment B3 · Real-only M3 V2. The B2 Fourier branch is frozen and the spatial branch starts from scratch")
code(r'''
RUN_B_M3 = False
if RUN_B_M3:
    real_m2 = best("B_M2_real", trained=True)
    train_cli("B_M3_real", "m3_v2", 1e-4, (
        "--pretrained-m2", real_m2, "--mse-weight", 0,
        "--log-mse-weight", .02, "--preservation-weight", .05, "--correction-weight", .05,
    ))
''')
md("## 14. Experiment C · Synthetic-to-Real fine-tuning")
md("### C1 · From synthetic M1 weights")
code(r'''
RUN_C_M1 = False
if RUN_C_M1:
    train_cli("C_M1_finetune", "m1", 1e-4, ("--init-checkpoint", PRE / "m1_best.pt"))
''')
md("### C2 · From synthetic M2 weights")
code(r'''
RUN_C_M2 = False
if RUN_C_M2:
    train_cli("C_M2_finetune", "m2", 1e-4, ("--init-checkpoint", PRE / "m2_best.pt"))
''')
md("### C3 · From synthetic M3 V2 weights. The Fourier branch is frozen. Fixed teacher C2 or B2")
code(r'''
TEACHER_LABEL = "C_M2_finetune"
RUN_C_M3_FROZEN = False
if RUN_C_M3_FROZEN:
    real_teacher = best(TEACHER_LABEL, trained=True)
    train_cli("C_M3_frozen", "m3_v2", 1e-4, (
        "--init-checkpoint", PRE / "m3_v2_best.pt", "--teacher-checkpoint", real_teacher,
        "--mse-weight", 0, "--log-mse-weight", .02, "--preservation-weight", .05,
        "--correction-weight", .05,
    ))
''')
md("### C4 · M3 V2 joint. Separate LR for the Fourier and spatial branches. Default initialisation is synthetic M3")
code(r'''
JOINT_INIT = PRE / "m3_v2_best.pt"  # veya best("C_M3_frozen")
FOURIER_LR, SPATIAL_LR = 1e-5, 5e-5
RUN_C_M3_JOINT = False
if RUN_C_M3_JOINT:
    train_cli("C_M3_joint", "m3_v2", SPATIAL_LR, (
        "--init-checkpoint", JOINT_INIT, "--teacher-checkpoint", best(TEACHER_LABEL, trained=True),
        "--unfreeze-fourier", "--fourier-lr", FOURIER_LR, "--spatial-lr", SPATIAL_LR,
        "--mse-weight", 0, "--log-mse-weight", .02, "--preservation-weight", .05,
        "--correction-weight", .05,
    ))
''')
md("""
## 15. Full resume from the Drive checkpoint

The training command and the resume snapshot of the last completed epoch are on Drive. If the latest snapshot cannot be read, the verified copy of the previous epoch is used. In a new runtime, run the setup and verification cells first. The training budget and device type must match the snapshot.
""")
code(r'''
RESUME_LABEL = "C_M3_frozen"
RUN_RESUME = False
if RUN_RESUME:
    job = latest_job(RESUME_LABEL)
    args = json.loads((job / "command.json").read_text())
    run([*args, "--resume-state", locate(job, "resume.pt")])
''')
md("""
## 16. Experiment D · When the official FHDMi test is available

D does not run on the local pilot splits. When the official test root and its source document are available, write the fields dataset=FHDMi, split=test, official_source and the verified dataset_sha256 into official_marker.json. dataset_fingerprint(MoireDataset(OFFICIAL_ROOT, split="test")) computes the hash for the verified payload. Point the model paths at the validation checkpoints chosen in advance.

Classical results are optional. They need a CSV that evaluates the same official samples for Fast V1 and Global V6 with the columns id, model, input_psnr, input_ssim, input_mse, output_psnr, output_ssim, output_mse. The accompanying protocol record contains Python's colab_workflow.METRIC_PROTOCOL value with the same dataset_sha256. The existing classical FHDMi pilot CSVs are not added to this official test automatically.
""")
code(r'''
OFFICIAL_ROOT = ROOT / "data/fhdmi_official"
OFFICIAL_MARKER = DRIVE / "official_marker.json"
CLASSICAL_CSV = None
CLASSICAL_PROTOCOL = None
RUN_OFFICIAL_TEST = False
if RUN_OFFICIAL_TEST:
    destination = RUNS / f"D_official_test_{tag()}"
    args = ["python/colab_workflow.py", "official-test", "--dataset-root", OFFICIAL_ROOT,
            "--local-real", REAL, "--official-marker", OFFICIAL_MARKER, "--output", destination,
            "--batch-size", BATCH, "--m1", best("C_M1_finetune"), "--m2", best("C_M2_finetune"),
            "--m3-v2", best("C_M3_frozen")]
    if CLASSICAL_CSV is not None or CLASSICAL_PROTOCOL is not None:
        if CLASSICAL_CSV is None or CLASSICAL_PROTOCOL is None:
            raise ValueError("The classical CSV and the protocol file are required together.")
        args += ["--classical-csv", CLASSICAL_CSV, "--classical-protocol", CLASSICAL_PROTOCOL]
    run(args)
''')
md("## 17. Persistent run summary on Drive")
code(r'''
recorded = registry()
display(pd.DataFrame.from_dict(recorded, orient="index") if recorded else pd.DataFrame())
write_json(RUNS / "notebook_session.json", {
    "gpu": gpu.name, "vram_bytes": gpu.total_memory, "torch": torch.__version__,
    "cuda": torch.version.cuda, "dtype": "float32", "runs": recorded,
})
print("Persistent working directory", RUNS)
''')

notebook = {
    "cells": cells, "nbformat": 4, "nbformat_minor": 4,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}},
}
file = ROOT / "colab_packages/MoireLab_Training.ipynb"
file.parent.mkdir(exist_ok=True)
file.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
print(f"{len(cells)} cells, code syntax checked: {file}")
