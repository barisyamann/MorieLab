"""Atomic epoch snapshots for resuming the existing trainer."""
import os
import random
import shutil

import numpy as np
import torch


def atomic_save(path, values, *, verify=None, keep_previous=False):
    temporary = path.with_suffix(".tmp")
    backup = path.with_name("resume_previous.pt")
    backup_temp = backup.with_suffix(".tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(values, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if verify is not None:
            verify(temporary)
        if keep_previous and path.is_file():
            try:
                verify(path)
            except Exception:
                # A corrupt primary should never overwrite the recovery copy.
                pass
            else:
                with path.open("rb") as source, backup_temp.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                    destination.flush()
                    os.fsync(destination.fileno())
                verify(backup_temp)
                backup_temp.replace(backup)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
        if keep_previous:
            backup_temp.unlink(missing_ok=True)


def read_resume(path):
    """Verify that a committed epoch snapshot is readable and internally consistent."""
    values = torch.load(path, map_location="cpu", weights_only=True)
    last = values["checkpoints"]["last.pt"]
    if not values["history"] or (last["epoch"], values["history"][-1]["epoch"]) != (values["epoch"],) * 2:
        raise ValueError(f"Inconsistent training snapshot: {path}")
    if not {"model_state_dict", "optimizer_state_dict", "config"} <= last.keys():
        raise ValueError(f"Incomplete training snapshot: {path}")
    if not {"rng", "scheduler", "best_metrics", "best_trained_metrics", "device"} <= values.keys():
        raise ValueError(f"Incomplete training progress: {path}")
    return values


def load_resume(path):
    try:
        return read_resume(path)
    except Exception as error:
        backup = path.with_name("resume_previous.pt")
        if path.name != "resume.pt" or not backup.is_file():
            raise
        restored = read_resume(backup)
        print(f"Primary resume snapshot unavailable ({error}); restored epoch {restored['epoch']} from {backup}.", flush=True)
        return restored


def rng_state(device, generator):
    name, values, position, has_gaussian, cached = np.random.get_state()
    state = {
        "python": random.getstate(), "numpy": (name, values.tolist(), position, has_gaussian, cached),
        "torch": torch.get_rng_state(), "loader": generator.get_state(),
    }
    if device.type == "mps":
        state["device"] = torch.mps.get_rng_state()
    elif device.type == "cuda":
        state["device"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state, device, generator):
    random.setstate(state["python"])
    name, values, position, has_gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), position, has_gaussian, cached))
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if device.type == "mps":
        torch.mps.set_rng_state(state["device"])
    elif device.type == "cuda":
        torch.cuda.set_rng_state(state["device"], device)


def commit_epoch(directory, device, generator, scheduler, epoch, progress):
    checkpoints = {
        filename: torch.load(directory / filename, weights_only=True, map_location="cpu")
        for filename in ("best.pt", "best_trained.pt", "last.pt") if (directory / filename).exists()
    }
    atomic_save(directory / "resume.pt", {
        "epoch": epoch, "checkpoints": checkpoints, "rng": rng_state(device, generator),
        "device": str(device), "scheduler": scheduler.state_dict() if scheduler else None,
        **progress,
    }, verify=read_resume, keep_previous=True)
