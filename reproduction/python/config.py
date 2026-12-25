
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_M2 = PROJECT_ROOT / "outputs/deep_learning/m2/20261213_160926_280732/checkpoints/best.pt"
PORTABLE_M2 = PROJECT_ROOT / "pretrained/m2_best.pt"


@dataclass
class TrainingConfig:

    # Paths
    dataset_root: Path = (
        PROJECT_ROOT / "data" / "synthetic_v3"
    )

    output_root: Path = (
        PROJECT_ROOT / "outputs" / "deep_learning"
    )

    # Model
    model_name: str = "m1"
    in_channels: int = 3

    # M1
    features: int = 32
    num_blocks: int = 4

    # M2
    frequency_features: int = 16
    frequency_initial_bias: float = -6.9
    protect_dc_component: bool = True

    # M3 V1
    spatial_features: int = 32
    spatial_blocks: int = 3

    # M3 V2
    v2_spatial_features: int = 16
    v2_spatial_blocks: int = 3
    max_correction: float = 0.1
    residual_guidance: bool = True
    adaptive_gate: bool = True
    dilation: bool = True
    learned_fusion: bool = True

    # Fourier initialization
    freeze_fourier: bool = True

    pretrained_m2: Path = PORTABLE_M2 if PORTABLE_M2.is_file() else ARCHIVED_M2

    init_checkpoint: Path | None = None

    # Dataset
    image_size: int = 256
    batch_size: int = 4
    num_workers: int = 0
    augment: bool = True

    # Training
    epochs: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    gradient_clip: float = 1.0
    seed: int = 42

    # Standard loss
    pixel_weight: float = 1.0
    frequency_weight: float = 0.0
    identity_weight: float = 0.0

    # Hybrid loss
    mse_weight: float = 5.0
    correction_weight: float = 0.05
    log_mse_weight: float = 0.0
    preservation_weight: float = 0.0
    loss_epsilon: float = 1e-6
    teacher_checkpoint: Path | None = None
    validation_reference: Path | None = None
    fourier_lr: float | None = None
    spatial_lr: float | None = None
    plateau_scheduler: bool = False

    # Early stopping
    patience: int = 10

    # Device
    device: str = "auto"

    @property
    def model_output_dir(self):

        return self.output_root / self.model_name
