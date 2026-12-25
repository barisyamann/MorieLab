
import pytest
import torch

from dataset import (
    MoireDataset,
    create_dataloaders,
    validate_source_splits
)


@pytest.fixture(scope="module")
def train_dataset():

    return MoireDataset(
        split="train",
        augment=False
    )


@pytest.fixture(scope="module")
def val_dataset():

    return MoireDataset(
        split="validation",
        augment=False
    )


@pytest.fixture(scope="module")
def test_dataset():

    return MoireDataset(
        split="test",
        augment=False
    )


def test_train_dataset_size(train_dataset):

    assert len(train_dataset) == 720


def test_validation_dataset_size(val_dataset):

    assert len(val_dataset) == 240


def test_test_dataset_size(test_dataset):

    assert len(test_dataset) == 240


def test_image_shape(train_dataset):

    sample = train_dataset[0]

    assert sample["corrupted"].shape == (
        3, 256, 256
    )

    assert sample["clean"].shape == (
        3, 256, 256
    )


def test_dtype(train_dataset):

    sample = train_dataset[0]

    assert sample["corrupted"].dtype == torch.float32

    assert sample["clean"].dtype == torch.float32


def test_pixel_range(train_dataset):

    sample = train_dataset[0]

    for key in ["corrupted", "clean"]:

        image = sample[key]

        assert torch.isfinite(image).all()

        assert image.min().item() >= 0

        assert image.max().item() <= 1


def test_id_format(train_dataset):

    sample = train_dataset[0]

    assert isinstance(sample["id"], str)

    assert len(sample["id"]) == 6

    assert sample["id"].isdigit()


def test_metadata(train_dataset):

    sample = train_dataset[0]

    assert sample["split"] == "train"

    assert sample["source_id"].startswith("SRC")

    assert sample["model"] in {
        "single",
        "multi",
        "spatial",
        "color",
        "multiplicative",
        "off-bin",
        "offbin",
        "localized",
        "curved"
    }

    assert sample["severity"] in {
        "mild",
        "moderate",
        "severe"
    }


def test_pair_alignment():

    # Known synthetic offset to verify that
    # augmentation preserves pixel alignment.

    torch.manual_seed(42)

    clean = torch.rand(3, 16, 16)

    corrupted = clean + 0.1

    for _ in range(20):

        corrupted_aug, clean_aug = (
            MoireDataset._paired_augmentation(
                corrupted,
                clean
            )
        )

        difference = corrupted_aug - clean_aug

        assert torch.allclose(
            difference,
            torch.full_like(difference, 0.1),
            atol=1e-6
        )


def test_augmentation_disabled_for_validation():

    with pytest.raises(ValueError):

        MoireDataset(
            split="validation",
            augment=True
        )


def test_augmentation_disabled_for_test():

    with pytest.raises(ValueError):

        MoireDataset(
            split="test",
            augment=True
        )


def test_source_split_integrity():

    summary = validate_source_splits()

    assert summary["train"] == {
        "sources": 30,
        "pairs": 720
    }

    assert summary["validation"] == {
        "sources": 10,
        "pairs": 240
    }

    assert summary["test"] == {
        "sources": 10,
        "pairs": 240
    }


def test_dataloader_batch():

    loaders = create_dataloaders(
        batch_size=4,
        num_workers=0
    )

    batch = next(iter(loaders["train"]))

    assert batch["corrupted"].shape == (
        4, 3, 256, 256
    )

    assert batch["clean"].shape == (
        4, 3, 256, 256
    )

    assert len(batch["id"]) == 4


def test_dataloader_batch_counts():

    loaders = create_dataloaders(
        batch_size=4,
        num_workers=0
    )

    assert len(loaders["train"]) == 180

    assert len(loaders["validation"]) == 60

    assert len(loaders["test"]) == 60


def test_all_image_pairs(
    train_dataset,
    val_dataset,
    test_dataset
):

    # Verify that every image pair can be
    # decoded and has the expected shape.

    for dataset in [
        train_dataset,
        val_dataset,
        test_dataset
    ]:

        for index in range(len(dataset)):

            sample = dataset[index]

            assert sample["clean"].shape == (
                3, 256, 256
            )

            assert sample["corrupted"].shape == (
                3, 256, 256
            )
