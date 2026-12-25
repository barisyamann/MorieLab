
from pathlib import Path

import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATASET_ROOT = (
    PROJECT_ROOT / "data" / "synthetic_v3"
)

VALID_SPLITS = ("train", "validation", "test")

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
}


class MoireDataset(Dataset):

    def __init__(
        self,
        root=DEFAULT_DATASET_ROOT,
        split="train",
        augment=False,
        image_size=256
    ):
        super().__init__()

        if split not in VALID_SPLITS:
            raise ValueError(
                f"Invalid split: {split}"
            )

        if augment and split != "train":
            raise ValueError(
                "Augmentation is allowed only for training."
            )

        self.root = Path(root)
        self.split = split
        self.augment = augment
        self.image_size = image_size

        self.split_dir = self.root / split

        self.clean_dir = self.split_dir / "clean"
        self.corrupted_dir = self.split_dir / "corrupted"

        self.metadata_path = (
            self.split_dir / "metadata.csv"
        )

        self.metadata = self._load_metadata()

        self.clean_files = self._index_images(
            self.clean_dir
        )

        self.corrupted_files = self._index_images(
            self.corrupted_dir
        )

        self._validate_pairs()

    def _load_metadata(self):

        if not self.metadata_path.is_file():
            raise FileNotFoundError(
                self.metadata_path
            )

        metadata = pd.read_csv(
            self.metadata_path,
            dtype={
                "ID": str,
                "SourceID": str
            },
            keep_default_na=False
        )

        required_columns = {
            "ID",
            "SourceID",
            "Split",
            "Model",
            "Severity",
            "Height",
            "Width"
        }

        missing = required_columns - set(
            metadata.columns
        )

        if missing:
            raise ValueError(
                f"Missing metadata columns: {missing}"
            )

        if metadata.empty:
            raise ValueError("Empty metadata.")

        if metadata["ID"].duplicated().any():
            raise ValueError("Duplicate image IDs.")

        if (metadata["ID"].str.strip() == "").any():
            raise ValueError("Empty image ID.")

        if (metadata["SourceID"].str.strip() == "").any():
            raise ValueError("Empty source ID.")

        if not (
            metadata["Split"] == self.split
        ).all():
            raise ValueError("Incorrect split metadata.")

        return metadata.reset_index(drop=True)

    @staticmethod
    def _index_images(directory):

        if not directory.is_dir():
            raise FileNotFoundError(directory)

        files = {}

        for path in sorted(directory.iterdir()):

            if (
                path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
            ):

                image_id = path.stem

                if image_id in files:
                    raise ValueError(
                        f"Duplicate image: {image_id}"
                    )

                files[image_id] = path

        return files

    def _validate_pairs(self):

        expected_ids = set(self.metadata["ID"])

        clean_ids = set(self.clean_files)
        corrupted_ids = set(self.corrupted_files)

        missing_clean = expected_ids - clean_ids

        missing_corrupted = (
            expected_ids - corrupted_ids
        )

        extra_clean = clean_ids - expected_ids

        extra_corrupted = (
            corrupted_ids - expected_ids
        )

        if any([
            missing_clean,
            missing_corrupted,
            extra_clean,
            extra_corrupted
        ]):
            raise ValueError(
                f"Dataset mismatch in {self.split}\n"
                f"Missing clean: {sorted(missing_clean)[:10]}\n"
                f"Missing corrupted: {sorted(missing_corrupted)[:10]}\n"
                f"Extra clean: {sorted(extra_clean)[:10]}\n"
                f"Extra corrupted: {sorted(extra_corrupted)[:10]}"
            )

    def _load_image(self, path):

        with Image.open(path) as image:

            image = image.convert("RGB")

            if self.image_size is not None:

                expected_size = (
                    self.image_size,
                    self.image_size
                )

                if image.size != expected_size:
                    raise ValueError(
                        f"Incorrect image size: {path}\n"
                        f"Expected: {expected_size}\n"
                        f"Actual: {image.size}"
                    )

            tensor = to_tensor(image)

        return tensor

    @staticmethod
    def _paired_augmentation(corrupted, clean):

        # Horizontal flip
        if torch.rand(1).item() < 0.5:

            corrupted = torch.flip(
                corrupted, dims=[2]
            )

            clean = torch.flip(
                clean, dims=[2]
            )

        # Vertical flip
        if torch.rand(1).item() < 0.5:

            corrupted = torch.flip(
                corrupted, dims=[1]
            )

            clean = torch.flip(
                clean, dims=[1]
            )

        # Rotation: 0, 90, 180, 270 degrees
        k = torch.randint(0, 4, (1,)).item()

        corrupted = torch.rot90(
            corrupted,
            k=k,
            dims=[1, 2]
        )

        clean = torch.rot90(
            clean,
            k=k,
            dims=[1, 2]
        )

        return (
            corrupted.contiguous(),
            clean.contiguous()
        )

    def __len__(self):

        return len(self.metadata)

    def __getitem__(self, index):

        row = self.metadata.iloc[index]

        image_id = row["ID"]

        corrupted = self._load_image(
            self.corrupted_files[image_id]
        )

        clean = self._load_image(
            self.clean_files[image_id]
        )

        expected_hw = (
            int(row["Height"]),
            int(row["Width"])
        )

        if (
            corrupted.shape != clean.shape
            or tuple(clean.shape[-2:]) != expected_hw
        ):
            raise ValueError(
                f"Image shape mismatch: {image_id}"
            )

        if self.augment:

            corrupted, clean = (
                self._paired_augmentation(
                    corrupted,
                    clean
                )
            )

        return {
            "corrupted": corrupted,
            "clean": clean,
            "id": image_id,
            "source_id": row["SourceID"],
            "model": row["Model"],
            "severity": row["Severity"],
            "split": self.split
        }


def available_splits(root=DEFAULT_DATASET_ROOT):
    root = Path(root)
    # Keep train and validation mandatory. A real pilot may precede the test release.
    return VALID_SPLITS if (root / "test").exists() else VALID_SPLITS[:2]


def validate_source_splits(root=DEFAULT_DATASET_ROOT, *, require_train_validation=True):

    root = Path(root)

    source_sets = {}
    image_sets = {}
    scene_sets = {}

    summary = {}

    splits = available_splits(root) if require_train_validation else tuple(
        split for split in VALID_SPLITS if (root / split).exists()
    )
    if not splits:
        raise ValueError(f"No dataset splits under {root}")
    for split in splits:

        metadata_path = (
            root / split / "metadata.csv"
        )

        metadata = pd.read_csv(
            metadata_path,
            dtype={
                "ID": str,
                "SourceID": str,
                "SceneID": str
            },
            keep_default_na=False
        )

        source_sets[split] = set(
            metadata["SourceID"]
        )

        image_sets[split] = set(
            metadata["ID"]
        )
        scene_sets[split] = set(metadata["SceneID"]) if "SceneID" in metadata else set()
        if "" in source_sets[split] or "" in image_sets[split] or "" in scene_sets[split]:
            raise ValueError(f"Empty sample, source or scene ID in {split}")

        if metadata["ID"].duplicated().any():
            raise ValueError(
                f"Duplicate IDs in {split}"
            )

        if not (metadata["Split"] == split).all():
            raise ValueError(
                f"Invalid split labels in {split}"
            )

        summary[split] = {
            "sources": len(source_sets[split]),
            "pairs": len(metadata)
        }

    for index, split_a in enumerate(splits):

        for split_b in splits[index + 1:]:

            source_overlap = (
                source_sets[split_a]
                & source_sets[split_b]
            )

            image_overlap = (
                image_sets[split_a]
                & image_sets[split_b]
            )

            if source_overlap:
                raise ValueError(
                    f"Source leakage: "
                    f"{split_a} / {split_b}: "
                    f"{source_overlap}"
                )

            if image_overlap:
                raise ValueError(
                    f"Image ID leakage: "
                    f"{split_a} / {split_b}: "
                    f"{image_overlap}"
                )
            scene_overlap = scene_sets[split_a] & scene_sets[split_b]
            if scene_overlap:
                raise ValueError(f"Scene leakage: {split_a} / {split_b}: {scene_overlap}")

    return summary


def create_dataloaders(
    root=DEFAULT_DATASET_ROOT,
    batch_size=4,
    num_workers=0,
    augment=True,
    seed=42
):

    validate_source_splits(root)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loaders = {}

    for split in available_splits(root):

        dataset = MoireDataset(
            root=root,
            split=split,
            augment=augment and split == "train"
        )

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            drop_last=False,
            pin_memory=False,
            generator=generator if split == "train" else None
        )

    return loaders


if __name__ == "__main__":

    print("=" * 60)
    print("MOIRELAB DATASET V3")
    print("=" * 60)

    summary = validate_source_splits()

    for split, info in summary.items():

        print(
            f"{split:12s} | "
            f"Sources: {info['sources']:3d} | "
            f"Pairs: {info['pairs']:4d}"
        )

    print("\nSource leakage check: PASSED")

    loaders = create_dataloaders(
        batch_size=4,
        num_workers=0
    )

    for split, loader in loaders.items():

        batch = next(iter(loader))

        print(f"\n[{split.upper()}]")

        print("Batches:", len(loader))
        print("IDs:", batch["id"])

        print(
            "Corrupted:",
            batch["corrupted"].shape
        )

        print(
            "Clean:",
            batch["clean"].shape
        )

        print(
            "Data type:",
            batch["corrupted"].dtype
        )

        print(
            "Pixel range:",
            batch["corrupted"].min().item(),
            batch["corrupted"].max().item()
        )

    print("\nDataset loader is ready.")
