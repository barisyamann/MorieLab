
import pandas as pd
import pytest
import torch
from PIL import Image

from dataset import create_dataloaders, validate_source_splits
from training_resume import atomic_save, load_resume, read_resume


def test_pilot_split_without_test_checks_scene_leakage(tmp_path):
    for split, scene in (("train", "a"), ("validation", "b")):
        folder = tmp_path / split
        for part in ("clean", "corrupted"):
            (folder / part).mkdir(parents=True)
            Image.new("RGB", (256, 256)).save(folder / part / f"{split}.png")
        pd.DataFrame([{
            "ID": split, "SourceID": split, "SceneID": scene, "Split": split, "Model": "real",
            "Severity": "unknown", "Width": 256, "Height": 256,
        }]).to_csv(folder / "metadata.csv", index=False)
    result = create_dataloaders(root=tmp_path, batch_size=1)
    assert set(result) == {"train", "validation"}
    assert next(iter(result["train"]))["clean"].shape == (1, 3, 256, 256)
    file = tmp_path / "validation/metadata.csv"
    pd.read_csv(file).assign(SceneID="a").to_csv(file, index=False)
    with pytest.raises(ValueError, match="Scene leakage"):
        validate_source_splits(tmp_path)


def test_checkpoint_recovers_previous_valid_snapshot(tmp_path):
    path = tmp_path / "resume.pt"
    def snapshot(epoch):
        return {
            "epoch": epoch, "history": [{"epoch": epoch}], "rng": {}, "scheduler": {},
            "device": "cpu", "best_metrics": {}, "best_trained_metrics": {},
            "checkpoints": {"last.pt": {"epoch": epoch, "config": {},
                                        "model_state_dict": {"x": torch.tensor(epoch)},
                                        "optimizer_state_dict": {}}},
        }
    atomic_save(path, snapshot(1), verify=read_resume, keep_previous=True)
    atomic_save(path, snapshot(2), verify=read_resume, keep_previous=True)
    assert load_resume(path)["epoch"] == 2
    path.write_bytes(b"incomplete")
    restored = load_resume(path)
    assert restored["epoch"] == 1
    atomic_save(path, snapshot(3), verify=read_resume, keep_previous=True)
    assert load_resume(path)["epoch"] == 3
    path.unlink()
    assert load_resume(path)["epoch"] == 1


def test_official_test_gate_requires_provenance_matching_payload(tmp_path):
    import json
    from colab_workflow import dataset_fingerprint, validate_official_test
    from dataset import MoireDataset

    directory = tmp_path / "official" / "test"
    for part in ("clean", "corrupted"):
        (directory / part).mkdir(parents=True)
        Image.new("RGB", (256, 256)).save(directory / part / "example.png")
    pd.DataFrame([{
        "ID": "example", "SourceID": "test_source", "SceneID": "test_scene",
        "Split": "test", "Model": "real", "Severity": "unknown", "Width": 256, "Height": 256,
    }]).to_csv(directory / "metadata.csv", index=False)
    root = directory.parent
    marker = tmp_path / "official.json"
    record = {"dataset": "FHDMi", "split": "validation", "official_source": "fixture",
              "dataset_sha256": dataset_fingerprint(MoireDataset(root, split="test"))}
    marker.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="official FHDMi"):
        validate_official_test(root, marker)
    record["split"] = "test"
    marker.write_text(json.dumps(record))
    assert validate_official_test(root, marker) == record["dataset_sha256"]
    Image.new("RGB", (256, 256), "green").save(directory / "clean/example.png")
    with pytest.raises(ValueError, match="test payload"):
        validate_official_test(root, marker)
