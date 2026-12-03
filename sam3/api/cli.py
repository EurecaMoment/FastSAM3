"""Configure a single-process API server before importing CUDA/model code."""

import argparse
import importlib
import json
import math
import os
import sys

from .config import get_checkpoint, load_environment


def configure(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-file", help="Configuration file (default: repository .env)"
    )
    parser.add_argument("--gpu", help="Visible GPU ID or UUID (default: 0)")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--served-model-name")
    parser.add_argument("--model", help="Path to a local SAM 3 checkpoint")
    parser.add_argument("--api-key")
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--max-batch-size", type=int)
    parser.add_argument("--max-gpu-memory-gb", type=float)
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check dependencies, checkpoint, CUDA, and compilation, then exit",
    )
    args = parser.parse_args(argv)
    try:
        load_environment(args.env_file)
    except ValueError as exc:
        parser.error(str(exc))
    fields = {
        "gpu": "CUDA_VISIBLE_DEVICES",
        "host": "SAM3_HOST",
        "port": "SAM3_PORT",
        "served_model_name": "SAM3_MODEL_NAME",
        "model": "SAM3_CHECKPOINT",
        "api_key": "SAM3_API_KEY",
        "max_num_seqs": "SAM3_CAPACITY",
        "max_batch_size": "SAM3_BATCH_SIZE",
        "max_gpu_memory_gb": "SAM3_MAX_GPU_MEMORY_GB",
        "gpu_memory_utilization": "SAM3_GPU_MEMORY_FRACTION",
    }
    for name, env_name in fields.items():
        value = getattr(args, name)
        if value is not None:
            os.environ[env_name] = str(value)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    try:
        for name, default, lower, upper in (
            ("SAM3_PORT", "8034", 1, 65535),
            ("SAM3_BATCH_SIZE", "32", 1, 64),
            ("SAM3_CAPACITY", "256", 1, 1024),
        ):
            if not lower <= int(os.getenv(name, default)) <= upper:
                raise ValueError(f"{name} must be between {lower} and {upper}")
        for name, default, lower, upper in (
            ("SAM3_MAX_GPU_MEMORY_GB", "37", 8, 37),
            ("SAM3_GPU_MEMORY_FRACTION", "0.40", 0, 1),
            ("SAM3_BATCH_WAIT_MS", "8", 0, 1000),
            ("SAM3_REQUEST_TIMEOUT", "120", 0, float("inf")),
        ):
            value = float(os.getenv(name, default))
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"Invalid {name}")
            if (
                name in {"SAM3_GPU_MEMORY_FRACTION", "SAM3_REQUEST_TIMEOUT"}
                and value == 0
            ):
                raise ValueError(f"{name} must be greater than zero")
        buckets = [
            int(n)
            for n in os.getenv("SAM3_GRAPH_BUCKETS", "1,2,4,8,12,16,24,32").split(",")
        ]
        if any(not 1 <= n <= 64 for n in buckets):
            raise ValueError(
                "SAM3_GRAPH_BUCKETS must contain batch sizes between 1 and 64"
            )
    except ValueError as exc:
        # Do not echo raw configuration values, which may contain secrets.
        parser.error(
            f"Invalid numeric configuration ({exc.__class__.__name__}); check port, batch size, graph buckets, capacity, and memory settings"
        )
    if os.getenv("SAM3_HOST", "127.0.0.1") not in {
        "127.0.0.1",
        "localhost",
        "::1",
    } and not os.getenv("SAM3_API_KEY"):
        parser.error("Set SAM3_API_KEY before binding to a non-loopback address")
    if not get_checkpoint().is_file():
        parser.error(
            f"Checkpoint not found: {get_checkpoint()}. Set SAM3_CHECKPOINT or pass --model."
        )
    return args, parser


def check_runtime():
    import torch

    # The validated Iluvatar CoreX wheel is built for Python 3.10.
    # Keep the native NVIDIA requirement and execute the same real kernel checks.
    corex = torch.cuda.is_available() and "Iluvatar" in torch.cuda.get_device_name(0)
    if corex:
        os.environ.setdefault("SAM3_COMPILE_BACKEND", "eager")
        from .corex_attention import install_corex_attention
        install_corex_attention()
    minimum_python = (3, 10) if corex else (3, 12)
    if sys.version_info < minimum_python:
        version = '.'.join(map(str, minimum_python))
        raise RuntimeError(f"FastSAM3 API requires Python {version} or newer on this backend")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable; check the NVIDIA driver, CUDA-enabled PyTorch, and --gpu"
        )
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "The selected GPU must support BF16 (NVIDIA Ampere or newer)"
        )
    # CUDA discovery alone cannot detect a driver/compiler mismatch. Compile and
    # execute one tiny kernel before attempting the expensive model warmup.
    probe = torch.ones(8, device="cuda")
    compiled = torch.compile(lambda value: value + 1, fullgraph=True)
    if not torch.equal(compiled(probe), probe + 1):
        raise RuntimeError("CUDA compilation check returned an unexpected result")
    # Check imports without loading weights, allocating graphs, or invoking training.
    importlib.import_module("sam3.api.server")
    importlib.import_module("sam3.api.video_engine")
    return {
        "checkpoint": str(get_checkpoint()),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "torch_compile": True,
        "ready_to_start": True,
    }


def main(argv=None):
    args, parser = configure(argv)
    try:
        details = check_runtime()
    except Exception as exc:
        message = str(exc).splitlines()
        message = message[0] if message else type(exc).__name__
        parser.error(
            f"Startup check failed: {message}. Check the driver/compiler requirements in README.md and install dependencies with bash scripts/setup_api.sh."
        )
    if args.check:
        print(json.dumps(details, indent=2))
        return
    import uvicorn

    uvicorn.run(
        "sam3.api.server:app",
        host=os.getenv("SAM3_HOST", "127.0.0.1"),
        port=int(os.getenv("SAM3_PORT", "8034")),
        workers=1,
        backlog=1024,
        timeout_keep_alive=30,
        access_log=False,
    )
