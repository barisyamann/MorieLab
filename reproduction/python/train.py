
import argparse
import json
import math
import time

from pathlib import Path
from dataclasses import asdict, fields
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from torch.optim import Adam
from tqdm import tqdm

from config import TrainingConfig
from dataset import create_dataloaders

from device import (
    get_device,
    set_seed,
    synchronize_device,
    print_device_info
)

from losses import (
    RestorationLoss,
    HybridRestorationLoss
)

from metrics import batch_psnr, calculate_batch_metrics
from training_resume import atomic_save, commit_epoch, load_resume, restore_rng

from models import (
    ResidualCNN,
    LearnableFourierFilter,
    HybridMoireModel,
    HybridMoireModelV2,
    HybridMoireModelV3,
)


HYBRID_SPATIAL_MODELS = ("m3_v2", "m3_v3")
HYBRID_MODELS = ("m3", *HYBRID_SPATIAL_MODELS)


# =====================================================
# Model Factory
# =====================================================

def build_model(config):

    if config.model_name == "m1":

        model = ResidualCNN(
            in_channels=config.in_channels,
            features=config.features,
            num_blocks=config.num_blocks
        )

    elif config.model_name == "m2":

        model = LearnableFourierFilter(
            in_channels=config.in_channels,
            features=config.frequency_features,
            protect_dc_component=(
                config.protect_dc_component
            ),
            initial_bias=(
                config.frequency_initial_bias
            )
        )

    elif config.model_name == "m3":

        model = HybridMoireModel(
            in_channels=config.in_channels,
            frequency_features=(
                config.frequency_features
            ),
            spatial_features=config.spatial_features,
            spatial_blocks=config.spatial_blocks,
            protect_dc_component=(
                config.protect_dc_component
            ),
            frequency_initial_bias=(
                config.frequency_initial_bias
            ),
            freeze_fourier=config.freeze_fourier
        )

    elif config.model_name in HYBRID_SPATIAL_MODELS:

        architecture = HybridMoireModelV3 if config.model_name == "m3_v3" else HybridMoireModelV2
        model = architecture(
            in_channels=config.in_channels,
            frequency_features=(
                config.frequency_features
            ),
            spatial_features=(
                config.v2_spatial_features
            ),
            spatial_blocks=(
                config.v2_spatial_blocks
            ),
            protect_dc_component=(
                config.protect_dc_component
            ),
            frequency_initial_bias=(
                config.frequency_initial_bias
            ),
            freeze_fourier=config.freeze_fourier,
            max_correction=config.max_correction,
            residual_guidance=config.residual_guidance,
            adaptive_gate=config.adaptive_gate,
            dilation=config.dilation,
            learned_fusion=config.learned_fusion,
        )

    else:

        raise ValueError(
            f"Unknown model: {config.model_name}"
        )

    # -------------------------------------------------
    # Optional pretrained checkpoint
    # -------------------------------------------------

    if config.init_checkpoint is not None:

        checkpoint_path = Path(
            config.init_checkpoint
        )

        if not checkpoint_path.is_file():

            raise FileNotFoundError(
                f"Checkpoint not found: "
                f"{checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        checkpoint_model = checkpoint.get(
            "model_name"
        )

        if checkpoint_model != config.model_name:

            raise ValueError(
                "Checkpoint architecture mismatch. "
                f"Expected {config.model_name}, "
                f"got {checkpoint_model}."
            )

        # Validate architecture-related settings.
        checkpoint_config = checkpoint.get(
            "config", {}
        )

        architecture_keys = [
            "in_channels"
        ]

        if config.model_name == "m1":

            architecture_keys += [
                "features",
                "num_blocks"
            ]

        elif config.model_name in ("m2", *HYBRID_MODELS):

            architecture_keys += [
                "frequency_features",
                "protect_dc_component"
            ]

        if config.model_name == "m3":

            architecture_keys += [
                "spatial_features",
                "spatial_blocks"
            ]

        elif config.model_name in HYBRID_SPATIAL_MODELS:

            architecture_keys += [
                "v2_spatial_features",
                "v2_spatial_blocks",
                "max_correction"
            ]

        for key in architecture_keys:

            if key not in checkpoint_config:
                continue

            saved_value = checkpoint_config[key]

            current_value = getattr(
                config, key
            )

            if saved_value != current_value:

                raise ValueError(
                    f"Checkpoint configuration "
                    f"mismatch for {key}: "
                    f"{saved_value} != {current_value}"
                )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        print(
            "Initialization checkpoint loaded:",
            checkpoint_path
        )

    # -------------------------------------------------
    # Initialize hybrid models using pretrained M2
    # -------------------------------------------------

    elif config.model_name in HYBRID_MODELS:

        checkpoint_path = Path(
            config.pretrained_m2
        )

        if not checkpoint_path.is_file():

            raise FileNotFoundError(
                f"Pretrained M2 checkpoint "
                f"not found: {checkpoint_path}"
            )

        model.load_pretrained_fourier(
            checkpoint_path
        )

        print(
            "Pretrained M2 loaded:",
            checkpoint_path
        )

    return model


# =====================================================
# Loss Factory
# =====================================================

def build_criterion(config):

    if config.model_name in HYBRID_SPATIAL_MODELS:

        return HybridRestorationLoss(
            pixel_weight=config.pixel_weight,
            frequency_weight=config.frequency_weight,
            identity_weight=config.identity_weight,
            mse_weight=config.mse_weight,
            correction_weight=config.correction_weight,
            log_mse_weight=config.log_mse_weight,
            preservation_weight=config.preservation_weight,
            loss_epsilon=config.loss_epsilon,
        )

    return RestorationLoss(
        pixel_weight=config.pixel_weight,
        frequency_weight=config.frequency_weight,
        identity_weight=config.identity_weight
    )


def build_teacher(config, device):
    path = config.teacher_checkpoint or config.pretrained_m2
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint.get("model_name") != "m2":
        raise ValueError("A fixed M2 checkpoint is required for the teacher.")
    keys = {field.name for field in fields(TrainingConfig)}
    settings = {key: value for key, value in checkpoint["config"].items() if key in keys}
    settings.update(model_name="m2", init_checkpoint=path)
    return build_model(TrainingConfig(**settings)).to(device).requires_grad_(False).eval()


def build_optimizer(config, model):
    if config.model_name in HYBRID_MODELS:
        groups = []
        for name in ("fourier", "spatial"):
            parameters = [
                p for p in getattr(model, f"{name}_branch").parameters() if p.requires_grad
            ]
            if parameters:
                groups.append({
                    "params": parameters, "name": name,
                    "lr": getattr(config, f"{name}_lr") or config.learning_rate,
                })
        return Adam(groups, lr=config.learning_rate, weight_decay=config.weight_decay)
    return Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate, weight_decay=config.weight_decay,
    )


def build_scheduler(config, optimizer):
    if config.plateau_scheduler:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6,
        )
    return None


def gradient_norm(parameters):
    norms = [p.grad.detach().norm() for p in parameters if p.grad is not None]
    return torch.stack(norms).norm().item() if norms else 0.0


def device_memory(device):
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device)
    return None


# =====================================================
# Shared Forward and Loss Calculation
# =====================================================

def forward_and_loss(
    model, corrupted, clean, criterion, config, teacher=None, diagnostics=None,
):
    identity_prediction = model(clean) if config.identity_weight > 0 else None
    if config.model_name not in HYBRID_SPATIAL_MODELS:
        prediction = model(corrupted)
        loss, components = criterion(prediction, clean, identity_prediction)
        return prediction, loss, components

    prediction, details = model(corrupted, return_details=True)
    baseline = None
    if config.preservation_weight > 0 or diagnostics is not None:
        with torch.no_grad():
            if teacher is not None:
                baseline = teacher(corrupted)
            elif model.freeze_fourier:
                baseline = details["fourier_restored"]
            elif config.preservation_weight > 0:
                raise ValueError("Joint preservation requires a fixed M2 teacher.")

    loss, components = criterion(
        prediction, clean, identity_prediction,
        correction=details["spatial_residual"], baseline_prediction=baseline,
    )
    if diagnostics is not None:
        diagnostics.update(details)
        diagnostics["baseline"] = baseline
    return prediction, loss, components


# =====================================================
# Loss Accumulation
# =====================================================

def initialize_loss_totals(config):

    totals = {
        "total": 0.0,
        "pixel": 0.0,
        "frequency": 0.0,
        "identity": 0.0
    }

    if config.model_name in HYBRID_SPATIAL_MODELS:

        totals["mse"] = 0.0
        totals["correction"] = 0.0
        totals["log_mse"] = 0.0
        totals["preservation"] = 0.0

    return totals


def accumulate_losses(
    totals,
    components,
    batch_size
):

    for key in totals:

        totals[key] += (
            components[key].item()
            * batch_size
        )


# =====================================================
# Training
# =====================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    config,
    epoch,
    teacher=None,
    first_batch_callback=None,
):

    model.train()
    norms = {"gradient_norm": 0.0, "fourier_gradient_norm": 0.0, "spatial_gradient_norm": 0.0}
    memory_samples = []

    totals = initialize_loss_totals(
        config
    )

    sample_count = 0

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    progress = tqdm(
        loader,
        desc=f"Train {epoch:02d}",
        leave=False
    )

    for batch in progress:

        corrupted = batch["corrupted"].to(
            device
        )

        clean = batch["clean"].to(
            device
        )

        batch_size = corrupted.size(0)

        optimizer.zero_grad(
            set_to_none=True
        )

        # ---------------------------------------------
        # Forward pass and loss
        # ---------------------------------------------

        prediction, loss, components = (
            forward_and_loss(
                model,
                corrupted,
                clean,
                criterion,
                config,
                teacher,
            )
        )

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                f"Non-finite training loss "
                f"at epoch {epoch}."
            )

        # ---------------------------------------------
        # Backpropagation
        # ---------------------------------------------

        loss.backward()
        batch_norms = {"gradient_norm": gradient_norm(trainable_parameters)}
        for branch in ("fourier", "spatial"):
            module = getattr(model, f"{branch}_branch", None)
            batch_norms[f"{branch}_gradient_norm"] = gradient_norm(module.parameters()) if module else 0.0
        if not all(math.isfinite(value) for value in batch_norms.values()):
            raise RuntimeError(f"Non-finite gradient at epoch {epoch}.")
        for key, value in batch_norms.items():
            norms[key] += value * batch_size
        if first_batch_callback is not None and sample_count == 0:
            first_batch_callback({
                **batch_norms,
                "components": {key: value.item() for key, value in components.items()},
                "device_memory_bytes": device_memory(device),
            })

        if config.gradient_clip > 0:

            torch.nn.utils.clip_grad_norm_(
                trainable_parameters,
                max_norm=config.gradient_clip,
                error_if_nonfinite=True
            )

        optimizer.step()
        memory = device_memory(device)
        if memory is not None:
            memory_samples.append(memory)

        # ---------------------------------------------
        # Accumulate metrics
        # ---------------------------------------------

        sample_count += batch_size

        accumulate_losses(
            totals,
            components,
            batch_size
        )

        postfix = {
            "loss": (
                f"{totals['total'] / sample_count:.5f}"
            )
        }

        if config.model_name in HYBRID_SPATIAL_MODELS:

            postfix["mse"] = (
                f"{totals['mse'] / sample_count:.5f}"
            )

            postfix["corr"] = (
                f"{totals['correction'] / sample_count:.5f}"
            )

        progress.set_postfix(
            postfix
        )

    if sample_count == 0:

        raise RuntimeError(
            "Training dataset is empty."
        )

    return {
        key: value / sample_count
        for key, value in {**totals, **norms}.items()
    } | {"sampled_device_memory_bytes": max(memory_samples, default=None)}


# =====================================================
# Validation
# =====================================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
    config,
    teacher=None,
    validation_reference=None,
    per_image=None,
):

    model.eval()

    totals = initialize_loss_totals(
        config
    )

    sample_count = 0
    paired = []
    detail_sums = dict.fromkeys((
        "mask_mean", "mask_std", "gate_mean", "gate_std", "gate_saturation", "mean_correction",
    ), 0.0)

    metric_values = {}

    absolute_error_total = 0.0

    for batch in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

        corrupted = batch["corrupted"].to(
            device
        )

        clean = batch["clean"].to(
            device
        )

        details = {} if config.model_name in HYBRID_SPATIAL_MODELS else None
        prediction, loss, components = (
            forward_and_loss(
                model,
                corrupted,
                clean,
                criterion,
                config,
                teacher,
                details,
            )
        )

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                "Non-finite validation loss."
            )

        batch_size = corrupted.size(0)

        sample_count += batch_size
        if details is not None:
            mask, gate = details["mask"].flatten(1), details["gate"].flatten(1)
            statistics = (
                ("mask_mean", mask.mean()), ("mask_std", mask.std(1, unbiased=False).mean()),
                ("gate_mean", gate.mean()), ("gate_std", gate.std(1, unbiased=False).mean()),
                ("gate_saturation", ((gate <= 0.05) | (gate >= 0.95)).float().mean()),
                ("mean_correction", details["spatial_residual"].abs().mean()),
            )
            for name, value in statistics:
                detail_sums[name] += value.item() * batch_size
            if validation_reference is not None:
                reference_psnr = prediction.new_tensor([validation_reference[image_id] for image_id in batch["id"]])
            elif details["baseline"] is not None:
                reference_psnr = batch_psnr(details["baseline"], clean)
            else:
                reference_psnr = None
            if reference_psnr is not None:
                gains = (batch_psnr(prediction, clean) - reference_psnr).tolist()
                paired.extend(gains)
                if per_image is not None:
                    for image_id, gain in zip(batch["id"], gains):
                        per_image.append({"id": image_id, "gain_over_m2": gain})

        accumulate_losses(
            totals,
            components,
            batch_size
        )

        # MAE calculated independently from
        # the weighted training loss.
        clipped_prediction = prediction.clamp(
            0.0, 1.0
        )

        batch_mae = (
            clipped_prediction - clean
        ).abs().mean().item()

        absolute_error_total += (
            batch_mae * batch_size
        )

        metrics = calculate_batch_metrics(
            corrupted,
            prediction,
            clean,
            calculate_ssim=True
        )

        for key, values in metrics.items():

            metric_values.setdefault(
                key, []
            ).extend(
                values.tolist()
            )

    if sample_count == 0:

        raise RuntimeError(
            "Validation dataset is empty."
        )

    # ---------------------------------------------
    # Average restoration metrics
    # ---------------------------------------------

    summary = {
        key: float(np.mean(values))
        for key, values in metric_values.items()
    }

    # ---------------------------------------------
    # Average loss components
    # ---------------------------------------------

    average_losses = {
        key: value / sample_count
        for key, value in totals.items()
    }

    summary["loss"] = (
        average_losses["total"]
    )

    summary["pixel_loss"] = (
        average_losses["pixel"]
    )

    summary["frequency_loss"] = (
        average_losses["frequency"]
    )

    summary["identity_loss"] = (
        average_losses["identity"]
    )

    summary["mae"] = (
        absolute_error_total / sample_count
    )

    if config.model_name in HYBRID_SPATIAL_MODELS:

        summary["mse_loss"] = (
            average_losses["mse"]
        )

        summary["correction_loss"] = (
            average_losses["correction"]
        )

    # ---------------------------------------------
    # Restoration success percentages
    # ---------------------------------------------

    delta_psnr = np.asarray(
        metric_values["delta_psnr"]
    )

    tolerance = 0.0001

    summary["improved_pct"] = float(
        np.mean(delta_psnr > tolerance)
        * 100.0
    )

    summary["degraded_pct"] = float(
        np.mean(delta_psnr < -tolerance)
        * 100.0
    )

    summary["unchanged_pct"] = float(
        np.mean(
            np.abs(delta_psnr) <= tolerance
        ) * 100.0
    )

    if config.model_name in HYBRID_SPATIAL_MODELS:
        summary.update(
            log_mse_loss=average_losses["log_mse"],
            preservation_loss=average_losses["preservation"],
            **{key: value / sample_count for key, value in detail_sums.items()},
        )
        if paired:
            summary["m2_degradation_pct"] = float(100 * np.mean(np.asarray(paired) < -0.1))
    return summary


# =====================================================
# Configuration Serialization
# =====================================================

def serialize_config(config):

    return {
        key: str(value)
        if isinstance(value, Path)
        else value
        for key, value in asdict(config).items()
    }


def save_json(path, data):

    path = Path(path)

    temporary_path = path.with_suffix(
        ".tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            default=str,
            ensure_ascii=False
        )

    temporary_path.replace(
        path
    )


# =====================================================
# Checkpoint Management
# =====================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    config,
    epoch,
    best_psnr
):

    path = Path(path)

    checkpoint = {
        "epoch": epoch,

        "model_name": config.model_name,

        "model_state_dict": (
            model.state_dict()
        ),

        "optimizer_state_dict": (
            optimizer.state_dict()
        ),

        "best_psnr": float(best_psnr),

        "config": serialize_config(
            config
        )
    }

    temporary_path = path.with_suffix(
        ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_path
    )

    temporary_path.replace(
        path
    )


# =====================================================
# Argument Parser
# =====================================================

def parse_args():

    defaults = TrainingConfig()

    parser = argparse.ArgumentParser(
        description=(
            "MoireLab unified model training pipeline."
        )
    )

    # ---------------------------------------------
    # Model selection
    # ---------------------------------------------

    parser.add_argument(
        "--model",
        choices=[
            "m1",
            "m2",
            *HYBRID_MODELS,
        ],
        default=defaults.model_name
    )

    # ---------------------------------------------
    # Dataset settings
    # ---------------------------------------------

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=defaults.dataset_root
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=defaults.output_root
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=defaults.batch_size
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=defaults.num_workers
    )

    parser.add_argument(
        "--no-augment",
        action="store_true"
    )

    # ---------------------------------------------
    # Training parameters
    # ---------------------------------------------

    parser.add_argument(
        "--epochs",
        type=int,
        default=defaults.epochs
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=defaults.learning_rate
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=defaults.weight_decay
    )

    parser.add_argument(
        "--gradient-clip",
        type=float,
        default=defaults.gradient_clip
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.seed
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=defaults.patience
    )

    # ---------------------------------------------
    # Device
    # ---------------------------------------------

    parser.add_argument(
        "--device",
        choices=[
            "auto",
            "cpu",
            "mps",
            "cuda"
        ],
        default=defaults.device
    )

    # ---------------------------------------------
    # Standard loss weights
    # ---------------------------------------------

    parser.add_argument(
        "--pixel-weight",
        type=float,
        default=defaults.pixel_weight
    )

    parser.add_argument(
        "--frequency-weight",
        type=float,
        default=defaults.frequency_weight
    )

    parser.add_argument(
        "--identity-weight",
        type=float,
        default=defaults.identity_weight
    )

    # ---------------------------------------------
    # Hybrid V2 loss settings
    # ---------------------------------------------

    parser.add_argument(
        "--mse-weight",
        type=float,
        default=defaults.mse_weight
    )

    parser.add_argument(
        "--correction-weight",
        type=float,
        default=defaults.correction_weight
    )

    parser.add_argument(
        "--max-correction",
        type=float,
        default=defaults.max_correction
    )

    # ---------------------------------------------
    # Pretrained checkpoints
    # ---------------------------------------------

    parser.add_argument(
        "--pretrained-m2",
        type=Path,
        default=defaults.pretrained_m2
    )

    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None
    )

    # ---------------------------------------------
    # Fourier branch control
    # ---------------------------------------------

    parser.add_argument(
        "--unfreeze-fourier",
        action="store_true"
    )

    for flag in ("log-mse-weight", "preservation-weight", "loss-epsilon", "fourier-lr", "spatial-lr"):
        parser.add_argument(f"--{flag}", type=float, default=getattr(defaults, flag.replace("-", "_")))
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--validation-reference", type=Path)
    parser.add_argument("--plateau-scheduler", action="store_true")
    for option in ("residual-guidance", "adaptive-gate", "dilation", "learned-fusion"):
        parser.add_argument(f"--no-{option}", action="store_true")
    parser.add_argument("--pause-after", type=int)
    parser.add_argument("--resume-state", type=Path)
    args = parser.parse_args()
    if args.pause_after is not None and not 0 < args.pause_after <= args.epochs:
        parser.error("--pause-after must be between 1 and --epochs.")
    optional_rates = [rate for rate in (args.fourier_lr, args.spatial_lr) if rate is not None]
    if any(not math.isfinite(rate) or rate <= 0 for rate in optional_rates):
        parser.error("Branch learning rates must be finite and positive.")
    if args.fourier_lr is not None and (not args.unfreeze_fourier or args.model not in HYBRID_MODELS):
        parser.error("Fourier learning rate requires an unfrozen hybrid model.")
    if args.spatial_lr is not None and args.model not in HYBRID_MODELS:
        parser.error("Spatial learning rate requires a hybrid model.")
    if args.model not in HYBRID_SPATIAL_MODELS and any((
        args.no_residual_guidance, args.no_adaptive_gate, args.no_dilation, args.no_learned_fusion,
    )):
        parser.error("Architecture ablations require M3 V2 or V3.")
    if any(not math.isfinite(value) or value < 0 for value in (args.log_mse_weight, args.preservation_weight)):
        parser.error("Log-MSE and preservation weights must be finite and non-negative.")
    if args.model not in HYBRID_SPATIAL_MODELS and (args.log_mse_weight or args.preservation_weight or args.teacher_checkpoint):
        parser.error("Log-MSE, preservation, and teacher are supported by M3 V2 and V3.")
    if not math.isfinite(args.loss_epsilon) or args.loss_epsilon <= 0:
        parser.error("Loss epsilon must be finite and positive.")

    # ---------------------------------------------
    # Validate numeric parameters
    # ---------------------------------------------

    numeric_values = [
        args.lr,
        args.weight_decay,
        args.gradient_clip,
        args.pixel_weight,
        args.frequency_weight,
        args.identity_weight,
        args.mse_weight,
        args.correction_weight,
        args.max_correction
    ]

    if not all(
        math.isfinite(value)
        for value in numeric_values
    ):

        parser.error(
            "Numeric parameters must be finite."
        )

    if args.epochs < 1:

        parser.error(
            "Epochs must be positive."
        )

    if args.batch_size < 1:

        parser.error(
            "Batch size must be positive."
        )

    if args.num_workers < 0:

        parser.error(
            "Num workers cannot be negative."
        )

    if args.lr <= 0:

        parser.error(
            "Learning rate must be positive."
        )

    if args.patience < 1:

        parser.error(
            "Patience must be positive."
        )

    if args.seed < 0 or args.seed >= 2**32:

        parser.error(
            "Seed must be between 0 and 2**32 - 1."
        )

    if (
        args.weight_decay < 0
        or args.gradient_clip < 0
    ):

        parser.error(
            "Invalid optimizer parameters."
        )

    if (
        args.pixel_weight < 0
        or args.frequency_weight < 0
        or args.identity_weight < 0
        or args.mse_weight < 0
        or args.correction_weight < 0
    ):

        parser.error(
            "Loss weights must be non-negative."
        )

    active_loss_weight = (
        args.pixel_weight
        + args.frequency_weight
        + args.identity_weight
    )

    if args.model in HYBRID_SPATIAL_MODELS:

        active_loss_weight += (
            args.mse_weight
            + args.correction_weight
            + args.log_mse_weight
            + args.preservation_weight
        )

    if active_loss_weight <= 0:

        parser.error(
            "At least one active loss weight "
            "must be positive."
        )

    if args.max_correction <= 0:

        parser.error(
            "Maximum correction must be positive."
        )

    return args


# =====================================================
# Training Configuration
# =====================================================

def create_config(args):

    return TrainingConfig(
        model_name=args.model,

        dataset_root=args.dataset_root,
        output_root=args.output_root,

        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,

        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,

        device=args.device,

        pixel_weight=args.pixel_weight,
        frequency_weight=args.frequency_weight,
        identity_weight=args.identity_weight,

        mse_weight=args.mse_weight,
        correction_weight=args.correction_weight,
        log_mse_weight=args.log_mse_weight,
        preservation_weight=args.preservation_weight,
        loss_epsilon=args.loss_epsilon,
        teacher_checkpoint=args.teacher_checkpoint,
        validation_reference=args.validation_reference,
        fourier_lr=args.fourier_lr,
        spatial_lr=args.spatial_lr,
        plateau_scheduler=args.plateau_scheduler,
        max_correction=args.max_correction,
        residual_guidance=not args.no_residual_guidance,
        adaptive_gate=not args.no_adaptive_gate,
        dilation=not args.no_dilation,
        learned_fusion=not args.no_learned_fusion,

        augment=not args.no_augment,

        seed=args.seed,
        patience=args.patience,

        pretrained_m2=args.pretrained_m2,
        init_checkpoint=args.init_checkpoint,

        freeze_fourier=(
            not args.unfreeze_fourier
        )
    )


# =====================================================
# Training Information
# =====================================================

def print_training_info(
    config,
    model,
    loaders,
    device,
    run_dir
):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    frozen_parameters = (
        total_parameters
        - trainable_parameters
    )

    print("\n" + "=" * 60)

    print(
        f"MOIRELAB "
        f"{config.model_name.upper()} TRAINING"
    )

    print("=" * 60)

    print(
        "Total parameters:",
        total_parameters
    )

    print(
        "Trainable parameters:",
        trainable_parameters
    )

    print(
        "Frozen parameters:",
        frozen_parameters
    )

    print("Device:", device)

    print(
        "Dataset:",
        config.dataset_root
    )

    print(
        "Training pairs:",
        len(loaders["train"].dataset)
    )

    print(
        "Validation pairs:",
        len(loaders["validation"].dataset)
    )

    print(
        "Batch size:",
        config.batch_size
    )

    print(
        "Epochs:",
        config.epochs
    )

    print(
        "Learning rate:",
        config.learning_rate
    )

    print(
        "Weight decay:",
        config.weight_decay
    )

    print(
        "Gradient clipping:",
        config.gradient_clip
    )

    print(
        "Seed:",
        config.seed
    )

    print(
        "Early stopping patience:",
        config.patience
    )

    print(
        "Augmentation:",
        config.augment
    )

    print(
        "Output:",
        run_dir
    )

    # ---------------------------------------------
    # Hybrid model information
    # ---------------------------------------------

    if config.model_name in HYBRID_MODELS:

        print(
            "Fourier frozen:",
            config.freeze_fourier
        )

        print(
            "Initialization checkpoint:",
            config.init_checkpoint
            or config.pretrained_m2
        )

    elif config.init_checkpoint is not None:

        print(
            "Initialization checkpoint:",
            config.init_checkpoint
        )

    # ---------------------------------------------
    # Loss information
    # ---------------------------------------------

    print("\nLOSS CONFIGURATION")

    print(
        "Pixel weight:",
        config.pixel_weight
    )

    print(
        "Frequency weight:",
        config.frequency_weight
    )

    print(
        "Identity weight:",
        config.identity_weight
    )

    if config.model_name in HYBRID_SPATIAL_MODELS:

        print(
            "MSE weight:",
            config.mse_weight
        )

        print(
            "Correction weight:",
            config.correction_weight
        )

        print(
            "Maximum spatial correction:",
            config.max_correction
        )

        print(
            "Spatial features:",
            config.v2_spatial_features
        )

        print(
            "Multi-scale blocks:",
            config.v2_spatial_blocks
        )

    return (
        total_parameters,
        trainable_parameters
    )


# =====================================================
# Epoch History Record
# =====================================================

def create_epoch_record(
    epoch,
    train_metrics,
    validation_metrics,
    train_seconds,
    epoch_seconds,
    config
):

    record = {
        "epoch": epoch,

        # Training losses
        "train_loss":
            train_metrics["total"],

        "train_pixel_loss":
            train_metrics["pixel"],

        "train_frequency_loss":
            train_metrics["frequency"],

        "train_identity_loss":
            train_metrics["identity"],

        # Validation losses
        "val_loss":
            validation_metrics["loss"],

        "val_pixel_loss":
            validation_metrics["pixel_loss"],

        "val_frequency_loss":
            validation_metrics["frequency_loss"],

        "val_identity_loss":
            validation_metrics["identity_loss"],

        "val_mae":
            validation_metrics["mae"],

        # PSNR metrics
        "input_psnr":
            validation_metrics["input_psnr"],

        "val_psnr":
            validation_metrics["output_psnr"],

        "delta_psnr":
            validation_metrics["delta_psnr"],

        # SSIM metrics
        "input_ssim":
            validation_metrics["input_ssim"],

        "val_ssim":
            validation_metrics["output_ssim"],

        "delta_ssim":
            validation_metrics["delta_ssim"],

        # MSE metrics
        "input_mse":
            validation_metrics["input_mse"],

        "val_mse":
            validation_metrics["output_mse"],

        # Restoration percentages
        "improved_pct":
            validation_metrics["improved_pct"],

        "degraded_pct":
            validation_metrics["degraded_pct"],

        "unchanged_pct":
            validation_metrics["unchanged_pct"],

        # Runtime
        "train_seconds": train_seconds,

        "epoch_seconds": epoch_seconds,

        "learning_rate":
            config.learning_rate
    }

    # ---------------------------------------------
    # Hybrid V2 loss components
    # ---------------------------------------------

    if config.model_name in HYBRID_SPATIAL_MODELS:

        record["train_mse_loss"] = (
            train_metrics["mse"]
        )

        record["train_correction_loss"] = (
            train_metrics["correction"]
        )

        record["val_mse_loss"] = (
            validation_metrics["mse_loss"]
        )

        record["val_correction_loss"] = (
            validation_metrics["correction_loss"]
        )

    return record


# =====================================================
# Print Epoch Result
# =====================================================

def print_epoch_result(
    epoch,
    config,
    record,
    improved
):

    message = (
        f"Epoch {epoch:02d}/{config.epochs:02d} | "
        f"Train: {record['train_loss']:.6f} | "
        f"Val: {record['val_loss']:.6f} | "
        f"PSNR: {record['val_psnr']:.4f} dB | "
        f"Delta: {record['delta_psnr']:+.4f} dB | "
        f"SSIM: {record['val_ssim']:.4f} | "
    )

    if config.model_name in HYBRID_SPATIAL_MODELS:

        message += (
            f"MSE: "
            f"{record['val_mse_loss']:.6f} | "
            f"Corr: "
            f"{record['val_correction_loss']:.6f} | "
        )

    message += (
        f"Time: {record['epoch_seconds']:.1f}s"
    )

    if improved:

        message += " | BEST"

    print(message)


# =====================================================
# Main Training Pipeline
# =====================================================

def main():

    # ---------------------------------------------
    # Configuration
    # ---------------------------------------------

    args = parse_args()

    config = create_config(
        args
    )

    set_seed(
        config.seed
    )

    device = get_device(
        config.device
    )

    print_device_info(
        device
    )

    # ---------------------------------------------
    # Dataset loaders
    # ---------------------------------------------

    loaders = create_dataloaders(
        root=config.dataset_root,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        augment=config.augment,
        seed=config.seed
    )

    if len(loaders["train"].dataset) == 0:

        raise RuntimeError(
            "Training dataset is empty."
        )

    if len(loaders["validation"].dataset) == 0:

        raise RuntimeError(
            "Validation dataset is empty."
        )

    # ---------------------------------------------
    # Model
    # ---------------------------------------------

    model = build_model(
        config
    ).to(device)

    # ---------------------------------------------
    # Loss
    # ---------------------------------------------

    criterion = build_criterion(
        config
    ).to(device)

    # ---------------------------------------------
    # Optimizer
    # ---------------------------------------------

    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer)
    teacher = None
    needs_fixed_teacher = (
        not config.freeze_fourier
        or config.teacher_checkpoint is not None
        or config.init_checkpoint is not None
    )
    if config.preservation_weight and needs_fixed_teacher:
        teacher = build_teacher(config, device)

    # ---------------------------------------------
    # Output directories
    # ---------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_dir = (
        config.model_output_dir
        / timestamp
    )

    resume = None
    if args.resume_state:
        state_path = args.resume_state.resolve()
        resume = load_resume(state_path)
        run_dir = state_path.parents[1]
        if resume["checkpoints"]["last.pt"]["config"] != serialize_config(config) or resume["device"] != str(device):
            raise ValueError("Resume configuration and device must match the saved run.")

    checkpoint_dir = run_dir / "checkpoints"
    results_dir = run_dir / "results"
    if resume is None:
        checkpoint_dir.mkdir(parents=True, exist_ok=False)
        results_dir.mkdir()
        save_json(run_dir / "config.json", serialize_config(config))

    (
        total_parameters,
        trainable_count
    ) = print_training_info(
        config,
        model,
        loaders,
        device,
        run_dir
    )

    # =================================================
    # Initial Validation
    # =================================================

    validation_reference = None
    if config.validation_reference:
        reference = pd.read_csv(config.validation_reference, dtype={"id": str})
        reference = reference[reference.model == "M2 Final"].set_index("id", verify_integrity=True)
        if set(reference.index) != set(loaders["validation"].dataset.metadata.ID):
            raise ValueError("M2 validation reference image IDs do not match.")
        validation_reference = reference.output_psnr.to_dict()

    train_generator = loaders["train"].generator
    if resume is None:
        initial_metrics = validate(
            model, loaders["validation"], criterion, device, config, teacher, validation_reference,
        )
        save_json(results_dir / "initial_validation.json", initial_metrics)
        best_psnr = float(initial_metrics["output_psnr"])
        if not math.isfinite(best_psnr):
            raise RuntimeError("Non-finite initial validation PSNR.")
        best_epoch = 0
        best_metrics = {"epoch": 0, **initial_metrics}
        best_trained_psnr = float("-inf")
        best_trained_epoch = best_trained_metrics = None
        no_improvement = 0
        history = []
        previous_seconds = 0.0
        start_epoch = 1
        for filename in ("initial.pt", "best.pt"):
            save_checkpoint(checkpoint_dir / filename, model, optimizer, config, 0, best_psnr)
        print(f"Initial validation PSNR {best_psnr:.4f} dB", flush=True)
    else:
        history = resume["history"]
        start_epoch = resume["epoch"] + 1
        previous_seconds = resume["total_seconds"]
        initial_metrics = resume["initial_metrics"]
        best_metrics, best_trained_metrics = resume["best_metrics"], resume["best_trained_metrics"]
        best_psnr, best_epoch = best_metrics["output_psnr"], best_metrics["epoch"]
        best_trained_psnr, best_trained_epoch = best_trained_metrics["output_psnr"], best_trained_metrics["epoch"]
        no_improvement = resume["no_improvement"]
        last = resume["checkpoints"]["last.pt"]
        model.load_state_dict(last["model_state_dict"], strict=True)
        optimizer.load_state_dict(last["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(resume["scheduler"])
        for filename, values in resume["checkpoints"].items():
            atomic_save(checkpoint_dir / filename, values)
        paired_file = results_dir / "paired_validation.csv"
        if paired_file.exists():
            paired_history = pd.read_csv(paired_file, dtype={"id": str})
            paired_history[paired_history.epoch < start_epoch].to_csv(paired_file, index=False)
        pd.DataFrame(history).to_csv(results_dir / "training_history.csv", index=False)
        restore_rng(resume["rng"], device, train_generator)
        print(f"Resuming after epoch {start_epoch - 1}", flush=True)

    stopped_early = no_improvement >= config.patience
    last_epoch = args.pause_after or config.epochs

    synchronize_device(device)

    total_start = time.perf_counter()

    for epoch in range(start_epoch, last_epoch + 1):
        if stopped_early:
            break

        synchronize_device(device)

        start = time.perf_counter()

        # ---------------------------------------------
        # Train
        # ---------------------------------------------

        train_metrics = train_one_epoch(
            model,
            loaders["train"],
            criterion,
            optimizer,
            device,
            config,
            epoch,
            teacher,
            (lambda data: save_json(results_dir / "first_batch.json", data)) if epoch == 1 else None,
        )

        synchronize_device(device)

        train_seconds = (
            time.perf_counter() - start
        )

        # ---------------------------------------------
        # Validation
        # ---------------------------------------------

        paired_rows = []
        validation_metrics = validate(
            model,
            loaders["validation"],
            criterion,
            device,
            config,
            teacher,
            validation_reference,
            paired_rows,
        )

        synchronize_device(device)

        epoch_seconds = (
            time.perf_counter() - start
        )

        # ---------------------------------------------
        # History
        # ---------------------------------------------

        record = create_epoch_record(
            epoch,
            train_metrics,
            validation_metrics,
            train_seconds,
            epoch_seconds,
            config
        )

        record.update({
            f"{group.get('name', 'optimizer')}_lr": group["lr"]
            for group in optimizer.param_groups
        })
        record["learning_rate"] = optimizer.param_groups[-1]["lr"]
        for key in ("gradient_norm", "fourier_gradient_norm", "spatial_gradient_norm", "sampled_device_memory_bytes"):
            record[key] = train_metrics[key]
        if config.model_name in HYBRID_SPATIAL_MODELS:
            record.update(
                train_log_mse=train_metrics["log_mse"],
                train_preservation=train_metrics["preservation"],
                **{key: validation_metrics.get(key) for key in (
                    "log_mse_loss", "preservation_loss", "mask_mean", "mask_std",
                    "gate_mean", "gate_std", "gate_saturation", "mean_correction", "m2_degradation_pct",
                )},
            )
        if scheduler is not None:
            scheduler.step(validation_metrics["output_psnr"])
        if paired_rows:
            with (results_dir / "paired_validation.csv").open("a", encoding="utf-8") as file:
                pd.DataFrame(paired_rows).assign(epoch=epoch).to_csv(file, index=False, header=epoch == 1)
        history.append(record)

        pd.DataFrame(history).to_csv(
            results_dir / "training_history.csv",
            index=False
        )

        # ---------------------------------------------
        # Best PSNR selection
        # ---------------------------------------------

        current_psnr = float(
            validation_metrics["output_psnr"]
        )

        if not math.isfinite(current_psnr):

            raise RuntimeError(
                f"Non-finite validation PSNR "
                f"at epoch {epoch}."
            )

        improved = (
            current_psnr > best_psnr
        )

        if improved:

            best_psnr = current_psnr

            best_epoch = epoch

            best_metrics = {
                "epoch": epoch,
                **validation_metrics
            }

            no_improvement = 0

            save_checkpoint(
                checkpoint_dir / "best.pt",
                model,
                optimizer,
                config,
                epoch,
                best_psnr
            )

        else:

            no_improvement += 1

        # ---------------------------------------------
        # Best actually trained model
        # ---------------------------------------------

        if current_psnr > best_trained_psnr:

            best_trained_psnr = (
                current_psnr
            )

            best_trained_epoch = epoch

            best_trained_metrics = {
                "epoch": epoch,
                **validation_metrics
            }

            save_checkpoint(
                checkpoint_dir / "best_trained.pt",
                model,
                optimizer,
                config,
                epoch,
                best_trained_psnr
            )

        # ---------------------------------------------
        # Last checkpoint
        # ---------------------------------------------

        save_checkpoint(
            checkpoint_dir / "last.pt",
            model,
            optimizer,
            config,
            epoch,
            best_psnr
        )

        commit_epoch(checkpoint_dir, device, train_generator, scheduler, epoch, {
            "history": history, "best_metrics": best_metrics,
            "best_trained_metrics": best_trained_metrics, "initial_metrics": initial_metrics,
            "total_seconds": previous_seconds + time.perf_counter() - total_start,
            "no_improvement": no_improvement,
        })

        # ---------------------------------------------
        # Terminal output
        # ---------------------------------------------

        print_epoch_result(
            epoch,
            config,
            record,
            improved
        )

        # ---------------------------------------------
        # Early stopping
        # ---------------------------------------------

        if no_improvement >= config.patience:

            stopped_early = True

            print(
                "\nEarly stopping triggered."
            )

            print(
                "Epochs without improvement:",
                no_improvement
            )

            break

    # =================================================
    # Final Summary
    # =================================================

    synchronize_device(device)

    total_seconds = (
        previous_seconds + time.perf_counter() - total_start
    )

    initial_psnr = (
        initial_metrics["output_psnr"]
    )

    best_ssim_record = max(
        history,
        key=lambda row: row["val_ssim"]
    )

    summary = {
        "model": config.model_name,

        "dataset": str(
            config.dataset_root
        ),

        "parameters": total_parameters,

        "trainable_parameters": (
            trainable_count
        ),

        "frozen_parameters": (
            total_parameters
            - trainable_count
        ),

        "device": str(device),

        "requested_epochs": config.epochs,

        "completed_epochs": len(history),

        "optimizer_updates": (
            len(history)
            * len(loaders["train"])
        ),

        "early_stopping_triggered": (
            stopped_early
        ),

        "best_epoch": best_epoch,

        "initial_psnr": initial_psnr,

        "best_validation_psnr": best_psnr,

        "gain_over_initial": (
            best_psnr - initial_psnr
        ),

        "best_trained_epoch": (
            best_trained_epoch
        ),

        "best_trained_psnr": (
            best_trained_psnr
        ),

        "best_trained_gain_over_initial": (
            best_trained_psnr - initial_psnr
        ),

        "best_trained_ssim_epoch": (
            best_ssim_record["epoch"]
        ),

        "best_trained_ssim": (
            best_ssim_record["val_ssim"]
        ),

        "total_seconds": total_seconds,

        "initial_metrics": initial_metrics,

        "best_metrics": best_metrics,

        "best_trained_metrics": (
            best_trained_metrics
        ),

        "config": serialize_config(
            config
        )
    }

    if config.model_name in HYBRID_MODELS:

        summary["fourier_frozen"] = (
            config.freeze_fourier
        )

    save_json(
        results_dir / "training_summary.json",
        summary
    )

    # =================================================
    # Final Terminal Output
    # =================================================

    print("\n" + "=" * 60)

    print("TRAINING COMPLETED")

    print("=" * 60)

    print(
        "Completed epochs:",
        len(history)
    )

    print(
        "Best epoch:",
        best_epoch
    )

    print(
        "Initial validation PSNR:",
        f"{initial_psnr:.4f} dB"
    )

    print(
        "Best validation PSNR:",
        f"{best_psnr:.4f} dB"
    )

    print(
        "Gain over initial:",
        f"{summary['gain_over_initial']:+.4f} dB"
    )

    print(
        "Best validation SSIM:",
        f"{best_metrics['output_ssim']:.4f}",
        "(PSNR-selected checkpoint)"
    )

    print(
        "Best trained epoch:",
        best_trained_epoch
    )

    print(
        "Best trained PSNR:",
        f"{best_trained_psnr:.4f} dB"
    )

    print(
        "Best trained SSIM:",
        f"{summary['best_trained_ssim']:.4f}",
        f"(Epoch "
        f"{summary['best_trained_ssim_epoch']})"
    )

    print(
        "Training seconds:",
        f"{total_seconds:.4f}"
    )

    if best_epoch == 0:

        print(
            "\nInitial model remained the best "
            "PSNR candidate."
        )

        print(
            "The best actually trained model "
            "was saved separately."
        )

    print(
        "\nInitial checkpoint:",
        checkpoint_dir / "initial.pt"
    )

    print(
        "Best checkpoint:",
        checkpoint_dir / "best.pt"
    )

    print(
        "Best trained checkpoint:",
        checkpoint_dir / "best_trained.pt"
    )

    print(
        "Last checkpoint:",
        checkpoint_dir / "last.pt"
    )

    print(
        "Results:",
        results_dir
    )


if __name__ == "__main__":

    main()
