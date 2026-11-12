# Standalone deployment validation

Validated on 2026-11-12 using the repository's Bash setup/start scripts in a newly created Conda environment. The API was launched without Slurm or a system service, as an unprivileged user, from outside the repository. The checkout path contained spaces. Tests used one GPU, device 0, and an existing SAM 3 checkpoint.

## Tested environment

- Linux x86-64, NVIDIA A100 80 GB, Python 3.12.16.
- PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128.
- NumPy 1.26.4, opencv-python-headless 4.11.0.86.
- Conda-provided C/C++ compilers and Ninja; no system compiler installation required.
- The host's R535 driver used an already installed NVIDIA CUDA 12.8 forward compatibility library. That library is a host prerequisite for this test setup; the repository does not install it or assume a machine-specific path. For a new host, use a CUDA 12.8 compatible driver as described in the README.
- Training/cluster packages `submitit` and `hydra` were absent. `pip check` passed.

`bash scripts/start_api.sh --check` successfully compiled and executed a CUDA kernel, checked the local checkpoint path, and imported the full service without loading model weights.

Rerunning `bash scripts/setup_api.sh` in the same environment also passed `pip check`. The existing `.env` had the same SHA-256 digest before and after setup and retained mode `600`, confirming that its configuration and API key were preserved.

## Model and HTTP checks

Both profiles completed model loading, compiled backbone and detector warmup, CUDA Graph capture, and 18 HTTP checks:

| Profile | Maximum batch | Captured graph buckets | Process ceiling | Allocator fraction | Observed peak process memory |
| --- | --- | --- | --- | --- | --- |
| Default | 32 | 1, 2, 4, 8, 12, 16, 24, 32 | 37 GB | 0.40 | 32.94 GB |
| Small batch | 1 | 1 | 24 GB | 0.24 | 8.81 GB |

Memory values are decimal GB, measured by the NVML process monitor at 100 ms intervals during these runs. They are observations for these workloads, not a sizing guarantee. The small-batch run also used queue capacity 64; the default used 256.

The 18 checks covered startup from another directory, model listing, API-key authentication, capabilities, text segmentation, batched images, box prompts, OpenAI Chat Completions, Chat SSE, interactive points and mask logits, cached-image prompts, image-session release, video upload, video text prompts, forward propagation, backward propagation over SSE, video reset/release, and session-resource cleanup. Inputs included the upstream truck image and a 12-frame excerpt of the upstream bedroom video. Both processes completed application shutdown after SIGTERM, and their GPU allocations were released.

## Scope

The supported deployment target is Linux x86-64 with an NVIDIA Ampere-or-newer GPU supporting BF16, a compatible driver, Conda, and an authorized SAM 3 checkpoint. GPU memory, batch size, allocator fraction, input resolution, and video length must be sized for each host. These checks do not establish compatibility with every GPU, CPU-only inference, native Windows/macOS inference, SAM 3.1 Object Multiplex, or maximum throughput on other hardware.

The CPU startup workflow checks Bash syntax, configuration precedence, paths containing spaces, operation outside the repository directory, early configuration errors, CLI help without PyTorch, and wheel packaging. Run it locally with `python -m unittest discover -s tests -v` after installing `python-dotenv`.
