# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

from importlib import import_module

__version__ = "0.1.0"

__all__ = ["build_sam3_image_model", "build_sam3_predictor"]


def __getattr__(name):
    # Configure GPU visibility before model_builder queries CUDA at import time.
    if name in __all__:
        value = getattr(import_module(".model_builder", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
