
import random

import numpy as np
import torch


def get_device(preferred="auto"):

    if preferred == "auto":

        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    if preferred == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

    elif preferred == "mps":

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available.")

    elif preferred != "cpu":

        raise ValueError(
            f"Invalid device: {preferred}"
        )

    return torch.device(preferred)


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    if torch.backends.mps.is_available():

        torch.mps.manual_seed(seed)


def synchronize_device(device):

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    elif device.type == "mps":

        torch.mps.synchronize()


def print_device_info(device):

    print("=" * 60)
    print("DEVICE INFORMATION")
    print("=" * 60)

    print("PyTorch:", torch.__version__)
    print("Selected device:", device)

    print(
        "CUDA available:",
        torch.cuda.is_available()
    )

    print(
        "MPS available:",
        torch.backends.mps.is_available()
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

    x = torch.rand(
        128, 128,
        device=device
    )

    y = x @ x

    synchronize_device(device)

    assert torch.isfinite(y).all().item()

    print("Device computation test: PASSED")


if __name__ == "__main__":

    set_seed(42)

    device = get_device()

    print_device_info(device)
