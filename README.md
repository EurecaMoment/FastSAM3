# FastSAM3

FastSAM3 is a community fork of Meta's [SAM 3](https://github.com/facebookresearch/sam3) repository. It keeps the upstream model implementation and adds an optimized, OpenAI-compatible HTTP inference service for image segmentation, interactive prompts, and video tracking.

## OpenAI-Compatible Inference API

The API returns segmentation data as JSON in an OpenAI Chat Completions response. It does not generate natural-language answers.

| Capability | Endpoint |
| --- | --- |
| Text-concept segmentation, including batched images | `POST /v1/chat/completions`, `POST /v1/segment`, `POST /v1/segment-batch` |
| Positive and negative boxes; text plus boxes | Chat Completions `extra_body`, or `/v1/segment` |
| Positive and negative points, instance boxes, candidate masks, iterative mask refinement | Chat Completions `extra_body`, or interactive image sessions |
| Repeated prompts against one encoded image | `/v1/interactive/sessions` |
| Video prompts and object tracking | `/v1/videos` sessions |
| Forward, backward, and bidirectional propagation with SSE | `/v1/videos/{id}/propagate` |

The adapter exposes inference capabilities rather than upstream training/evaluation workflows. Its default video backend uses the original SAM 3 checkpoint. An optional SAM 3.1 Object Multiplex backend uses the official `Sam3MultiplexVideoPredictor` through the same video-session HTTP endpoints; select it with the settings below.

### Bash + Conda Deployment

Run the inference service directly from Bash in a Conda environment. Slurm, `sbatch`, `srun`, Docker, and systemd are not required. The upstream cluster training tools are optional and are not installed or invoked by the API setup.

Use Linux x86-64 (glibc 2.28+, such as Ubuntu 20.04+), Conda, an NVIDIA Ampere-or-newer GPU with BF16 support, and a host NVIDIA driver compatible with CUDA 12.8 (R570 or newer is the straightforward choice). Setup installs Python 3.12, PyTorch 2.10.0, torchvision 0.25.0, CUDA runtime wheels, API dependencies, and a host compiler inside Conda for `torch.compile`; it requires no `sudo`. The default batch/memory profile comes from an A100 80 GB deployment. For smaller GPUs, lower the batch size and tune the memory fraction before starting.

The installation and API have been exercised in a fresh Conda environment with both batch 1 and the default batch 32 profile. See the [deployment validation record](docs/DEPLOYMENT_VALIDATION.md) for the tested environment, interface checks, and hardware limits.

```bash
git clone https://github.com/EurecaMoment/FastSAM3.git
cd FastSAM3
bash scripts/setup_api.sh
```

Setup creates or updates the `fastsam3` Conda environment and creates `.env` with a random API key if the file does not exist. Rerunning setup preserves an existing `.env`. Conda must be on `PATH`, or set `CONDA_EXE=/path/to/conda`; the scripts initialize Conda themselves, including non-interactive Bash shells.

Accept the model terms for [facebook/sam3 on Hugging Face](https://huggingface.co/facebook/sam3), then download the gated SAM 3 checkpoint:

```bash
conda activate fastsam3
hf auth login
hf download facebook/sam3 sam3.pt --local-dir checkpoints
```

An existing checkpoint can be reused by setting `SAM3_CHECKPOINT` in `.env` or passing `--model /path/to/sam3.pt` at startup. Weights and private configuration are excluded from Git.

### Start the Service

```bash
# Check imports, checkpoint, GPU, and a tiny compiled CUDA kernel.
bash scripts/start_api.sh --check

# Run in the foreground; Ctrl+C stops the service.
bash scripts/start_api.sh
```

The launcher activates Conda, switches to the repository directory, loads `.env`, and starts one Python server process. It defaults to GPU 0 and `http://127.0.0.1:8034`. GPU selection is applied before PyTorch or model imports. Compilation and CUDA Graph warmup on the first launch can take several minutes; readiness becomes available after warmup completes.

`--check` loads no model weights. It verifies that the installed driver and Conda compiler can execute a small `torch.compile` CUDA kernel, so a driver/compiler mismatch is caught before model loading. Older drivers may need an administrator update or NVIDIA-supported CUDA forward compatibility; this is a host prerequisite, not a Slurm dependency.

Override settings on the command line, for example:

```bash
bash scripts/start_api.sh --gpu 0 --host 0.0.0.0 --port 8034 \
    --model /path/to/sam3.pt --max-batch-size 16
```

On a GPU with less memory, start with `--max-batch-size 1`. The default memory fraction permits the allocator to use only 40% of the GPU; on a dedicated GPU, for example, `--gpu-memory-utilization 0.80` permits more memory while retaining the configured process ceiling. Complete model warmup and test the intended image/video workload before increasing batch size; `--check` alone does not establish that the model fits.

The generated `.env` supplies the API key for remote access. Configuration priority is **command-line flags > exported environment variables > `.env`**. An alternate file can be selected with `--env-file /path/to/service.env`; relative checkpoint/video paths resolve against the repository, independent of the launch directory. See `bash scripts/start_api.sh --help` for options. To use another Conda environment name:

```bash
bash scripts/setup_api.sh my-fastsam3
SAM3_CONDA_ENV=my-fastsam3 bash scripts/start_api.sh
```

For an already active environment, `python -m sam3.api` and `fastsam3-api` use the same configuration and startup checks. For a background process with ordinary Bash tools:

```bash
mkdir -p logs
nohup bash scripts/start_api.sh > logs/fastsam3.log 2>&1 &
echo $! > logs/fastsam3.pid
# Stop with: kill "$(cat logs/fastsam3.pid)"
```

Check readiness with `curl http://127.0.0.1:8034/healthz`. API documentation is at `http://127.0.0.1:8034/docs`; authenticated feature discovery is available at `GET /v1/capabilities` using the Bearer key from `.env`.

### OpenAI SDK Example

```python
import base64
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    base_url="http://127.0.0.1:8034/v1",
    api_key=os.environ["SAM3_API_KEY"],
)
image = base64.b64encode(Path("image.jpg").read_bytes()).decode()
response = client.chat.completions.create(
    model="sam3",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "truck"},
        {"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + image,
        }},
    ]}],
)
segmentation = json.loads(response.choices[0].message.content)
```

Install the client libraries separately with `pip install openai python-dotenv` to run this example from the repository directory.

For box/point prompts, reusable image sessions, video tracking, limits, and streaming details, see [the API reference](docs/API.md). Performance options and resource ceilings are configured through `.env`; see [`.env.example`](.env.example).

## Iluvatar TG-V200 / CoreX deployment

The local CoreX profile uses Python 3.10, the vendor PyTorch 2.7.1 / torchvision
0.22.1 wheels, CoreX SDK 1.2.0 and driver 4.3.0 on TG-V200 64 GiB cards. Keep
that vendor-matched environment; the NVIDIA CUDA wheels installed by
`setup_api.sh` target a different runtime. Run the same native API from this
repository with an already prepared CoreX environment:

```bash
conda activate fastsam3-corex
export CUDA_VISIBLE_DEVICES=10
export LD_LIBRARY_PATH=/usr/local/corex/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export SAM3_API_KEY=your-private-key
export TORCHINDUCTOR_CACHE_DIR="$PWD/runtime/corex/inductor"
export TRITON_CACHE_DIR="$PWD/runtime/corex/triton"
python -m sam3.api --model /absolute/path/to/sam3.pt --port 8044 \
    --max-batch-size 4 --gpu-memory-utilization 0.80
```

This profile retains the original complete checkpoint and BF16 autocast.
Attention uses explicit FP32 scores/softmax with 256-query blocks and converts
outputs back to the model dtype. It disables TF32 and selects the Dynamo eager
backend; the CoreX Inductor full-model path returned empty masks for a reference
image despite completing warmup. Real CUDA Graph capture/replay remains enabled
for image batches. `/health` reports `compile_backend` and `cuda_graph_batches`
so the active backend is explicit. The NVIDIA profile keeps its original
Inductor path and Python requirement.

CoreX process-memory protection calls the real vendor `libixml.so` management
interface using the process-record ABI declared by that SDK. It does not need
an NVIDIA command-line utility. `COREX_IXML_LIBRARY` can override the library
path. Mask connected-components postprocessing uses CPU OpenCV on this backend;
model layers and tracker inference stay on the selected GPU. Point-seeded video
objects use the upstream instance propagation path, including bounded and
reverse requests, while text-concept propagation continues to run detection.
All positive/negative video boxes enter the original geometric prompt encoder.
See the [CoreX validation record](docs/COREX_DEPLOYMENT_VALIDATION.md) for actual
image/video results and the precise runtime adaptations.

## SAM 3.1 Object Multiplex video backend

The video backend can be selected independently of image inference. The image
engine continues to use the complete SAM 3 checkpoint, while video sessions load
the complete SAM 3.1 Multiplex checkpoint without sharing parameters across the
two versions. Use a separate process/port when retaining an existing SAM 3 service:

```bash
export SAM3_VIDEO_MODEL_VERSION=sam3.1
export SAM3_VIDEO_CHECKPOINT=/absolute/path/to/sam3.1_multiplex.pt
export SAM3_VIDEO_GROUNDING_BATCH_SIZE=4
python -m sam3.api --model /absolute/path/to/sam3.pt --port 8046 \
    --max-batch-size 1 --gpu-memory-utilization 0.80
```

`/health` reports `video_model_version`, `video_parameter_count` and whether the
video predictor has been loaded; `/v1/capabilities` identifies the selected video
version. The `/v1/videos` upload/prompt/propagation/removal/reset endpoints retain
the same interface. Video objects use normalized points and XYWH boxes.

On the validated TG-V200 CoreX profile, detection processes four frames per
batch, while the original Multiplex bucket holds 16 objects. These are separate
settings. Video inference uses eager BF16 execution with complete FP32 reference
attention; CUDA Graphs apply to the image engine. The upstream Multiplex predictor
supports text, boxes and points and does not implement caller-supplied `add_mask`.
See the [SAM 3.1 validation record](docs/COREX_SAM31_VALIDATION.md) for full-video
results, interaction checks and memory/sequence limits.

## Upstream SAM 3 Project

The following documentation and model code are retained from the upstream SAM 3 repository.

Meta Superintelligence Labs

[Nicolas Carion](https://www.nicolascarion.com/)\*,
[Laura Gustafson](https://scholar.google.com/citations?user=c8IpF9gAAAAJ&hl=en)\*,
[Yuan-Ting Hu](https://scholar.google.com/citations?user=E8DVVYQAAAAJ&hl=en)\*,
[Shoubhik Debnath](https://scholar.google.com/citations?user=fb6FOfsAAAAJ&hl=en)\*,
[Ronghang Hu](https://ronghanghu.com/)\*,
[Didac Suris](https://www.didacsuris.com/)\*,
[Chaitanya Ryali](https://scholar.google.com/citations?user=4LWx24UAAAAJ&hl=en)\*,
[Kalyan Vasudev Alwala](https://scholar.google.co.in/citations?user=m34oaWEAAAAJ&hl=en)\*,
[Haitham Khedr](https://hkhedr.com/)\*, Andrew Huang,
[Jie Lei](https://jayleicn.github.io/),
[Tengyu Ma](https://scholar.google.com/citations?user=VeTSl0wAAAAJ&hl=en),
[Baishan Guo](https://scholar.google.com/citations?user=BC5wDu8AAAAJ&hl=en),
Arpit Kalla, [Markus Marks](https://damaggu.github.io/),
[Joseph Greer](https://scholar.google.com/citations?user=guL96CkAAAAJ&hl=en),
Meng Wang, [Peize Sun](https://peizesun.github.io/),
[Roman Rädle](https://scholar.google.com/citations?user=Tpt57v0AAAAJ&hl=en),
[Triantafyllos Afouras](https://www.robots.ox.ac.uk/~afourast/),
[Effrosyni Mavroudi](https://scholar.google.com/citations?user=vYRzGGEAAAAJ&hl=en),
[Katherine Xu](https://k8xu.github.io/)°,
[Tsung-Han Wu](https://patrickthwu.com/)°,
[Yu Zhou](https://yu-bryan-zhou.github.io/)°,
[Liliane Momeni](https://scholar.google.com/citations?user=Lb-KgVYAAAAJ&hl=en)°,
[Rishi Hazra](https://rishihazra.github.io/)°,
[Shuangrui Ding](https://mark12ding.github.io/)°,
[Sagar Vaze](https://sgvaze.github.io/)°,
[Francois Porcher](https://scholar.google.com/citations?user=LgHZ8hUAAAAJ&hl=en)°,
[Feng Li](https://fengli-ust.github.io/)°,
[Siyuan Li](https://siyuanliii.github.io/)°,
[Aishwarya Kamath](https://ashkamath.github.io/)°,
[Ho Kei Cheng](https://hkchengrex.com/)°,
[Piotr Dollar](https://pdollar.github.io/)†,
[Nikhila Ravi](https://nikhilaravi.com/)†,
[Kate Saenko](https://ai.bu.edu/ksaenko.html)†,
[Pengchuan Zhang](https://pzzhang.github.io/pzzhang/)†,
[Christoph Feichtenhofer](https://feichtenhofer.github.io/)†

\* core contributor, ° intern, † project lead, order is random within groups

[[`Paper`](https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/)]
[[`Project`](https://ai.meta.com/sam3)]
[[`Demo`](https://segment-anything.com/)]
[[`Blog`](https://ai.meta.com/blog/segment-anything-model-3/)]
[[`BibTeX`](#citing-sam-3)]

![SAM 3 architecture](assets/model_diagram.png?raw=true) SAM 3 is a unified foundation model for promptable segmentation in images and videos. It can detect, segment, and track objects using text or visual prompts such as points, boxes, and masks. Compared to its predecessor [SAM 2](https://github.com/facebookresearch/sam2), SAM 3 introduces the ability to exhaustively segment all instances of an open-vocabulary concept specified by a short text phrase or exemplars. Unlike prior work, SAM 3 can handle a vastly larger set of open-vocabulary prompts. It achieves 75-80% of human performance on our new [SA-CO benchmark](https://github.com/facebookresearch/sam3?tab=readme-ov-file#sa-co-dataset) which contains 270K unique concepts, over 50 times more than existing benchmarks.

This breakthrough is driven by an innovative data engine that has automatically annotated over 4 million unique concepts, creating the largest high-quality open-vocabulary segmentation dataset to date. In addition, SAM 3 introduces a new model architecture featuring a presence token that improves discrimination between closely related text prompts (e.g., “a player in white” vs. “a player in red”), as well as a decoupled detector–tracker design that minimizes task interference and scales efficiently with data.

<p align="center">
  <img src="assets/dog.gif" width=380 />
  <img src="assets/player.gif" width=380 />
</p>

## Latest updates

**03/27/2026 -- SAM 3.1 Object Multiplex is released. It introduces a shared-memory approach for joint multi-object tracking that is significantly faster without sacrificing accuracy.**

- A new suite of improved model checkpoints (denoted as **SAM 3.1**) are released on [Hugging Face](https://huggingface.co/facebook/sam3.1). See [`RELEASE_SAM3p1.md`](RELEASE_SAM3p1.md) for full details.
  * To use the new SAM 3.1 checkpoints, you need the latest model code from this repo. If you have installed an earlier version of this repo, pull the latest code from this repo (with `git pull`), and then reinstall the repo following [Installation](#installation) below.

## Installation

### Prerequisites

- Python 3.12 or higher
- PyTorch 2.7 or higher
- CUDA-compatible GPU with CUDA 12.6 or higher

1. **Create a new Conda environment:**

```bash
conda create -n sam3 python=3.12
conda deactivate
conda activate sam3
```

2. **Install PyTorch with CUDA support:**

```bash
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
```

3. **Clone the repository and install the package:**

```bash
git clone https://github.com/facebookresearch/sam3.git
cd sam3
pip install -e .
```

4. **Install additional dependencies for example notebooks or development:**

```bash
# For running example notebooks
pip install -e ".[notebooks]"

# For development
pip install -e ".[train,dev]"
```

5. **Optional dependencies for faster inference**
```bash
pip install einops ninja && pip install flash-attn-3 --no-deps --index-url https://download.pytorch.org/whl/cu128
pip install git+https://github.com/ronghanghu/cc_torch.git
```

## Getting Started

⚠️ Before using SAM 3, please request access to the checkpoints on the SAM 3
Hugging Face [repo](https://huggingface.co/facebook/sam3). Once accepted, you
need to be authenticated to download the checkpoints. You can do this by running
the following [steps](https://huggingface.co/docs/huggingface_hub/en/quick-start#authentication)
(e.g. `hf auth login` after generating an access token.)

### Basic Usage

```python
import torch
#################################### For Image ####################################
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
# Load the model
model = build_sam3_image_model()
processor = Sam3Processor(model)
# Load an image
image = Image.open("<YOUR_IMAGE_PATH.jpg>")
inference_state = processor.set_image(image)
# Prompt the model with text
output = processor.set_text_prompt(state=inference_state, prompt="<YOUR_TEXT_PROMPT>")

# Get the masks, bounding boxes, and scores
masks, boxes, scores = output["masks"], output["boxes"], output["scores"]

#################################### For Video ####################################

from sam3.model_builder import build_sam3_video_predictor

video_predictor = build_sam3_video_predictor()
video_path = "<YOUR_VIDEO_PATH>" # a JPEG folder or an MP4 video file
# Start a session
response = video_predictor.handle_request(
    request=dict(
        type="start_session",
        resource_path=video_path,
    )
)
response = video_predictor.handle_request(
    request=dict(
        type="add_prompt",
        session_id=response["session_id"],
        frame_index=0, # Arbitrary frame index
        text="<YOUR_TEXT_PROMPT>",
    )
)
output = response["outputs"]
```

## Examples

The `examples` directory contains notebooks demonstrating how to use SAM3 with
various types of prompts:

- [`sam3_image_predictor_example.ipynb`](examples/sam3_image_predictor_example.ipynb)
  : Demonstrates how to prompt SAM 3 with text and visual box prompts on images.
- [`sam3_video_predictor_example.ipynb`](examples/sam3_video_predictor_example.ipynb)
  : Demonstrates how to prompt SAM 3 with text prompts on videos, and doing
  further interactive refinements with points.
- [`sam3_image_batched_inference.ipynb`](examples/sam3_image_batched_inference.ipynb)
  : Demonstrates how to run batched inference with SAM 3 on images.
- [`sam3_agent.ipynb`](examples/sam3_agent.ipynb): Demonsterates the use of SAM
  3 Agent to segment complex text prompt on images.
- [`saco_gold_silver_vis_example.ipynb`](examples/saco_gold_silver_vis_example.ipynb)
  : Shows a few examples from SA-Co image evaluation set.
- [`saco_veval_vis_example.ipynb`](examples/saco_veval_vis_example.ipynb) :
  Shows a few examples from SA-Co video evaluation set.

There are additional notebooks in the examples directory that demonstrate how to
use SAM 3 for interactive instance segmentation in images and videos (SAM 1/2
tasks), or as a tool for an MLLM, and how to run evaluations on the SA-Co
dataset.

To run the Jupyter notebook examples:

```bash
# Make sure you have the notebooks dependencies installed
pip install -e ".[notebooks]"

# Start Jupyter notebook
jupyter notebook examples/sam3_image_predictor_example.ipynb
```

## Model

SAM 3 consists of a detector and a tracker that share a vision encoder. It has 848M parameters. The
detector is a DETR-based model conditioned on text, geometry, and image
exemplars. The tracker inherits the SAM 2 transformer encoder-decoder
architecture, supporting video segmentation and interactive refinement.

## Image Results

<div align="center">
<table style="min-width: 80%; border: 2px solid #ddd; border-collapse: collapse">
  <thead>
    <tr>
      <th rowspan="3" style="border-right: 2px solid #ddd; padding: 12px 20px">Model</th>
      <th colspan="3" style="text-align: center; border-right: 2px solid #ddd; padding: 12px 20px">Instance Segmentation</th>
      <th colspan="5" style="text-align: center; padding: 12px 20px">Box Detection</th>
    </tr>
    <tr>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">LVIS</th>
      <th style="text-align: center; border-right: 2px solid #ddd; padding: 12px 20px">SA-Co/Gold</th>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">LVIS</th>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">COCO</th>
      <th style="text-align: center; padding: 12px 20px">SA-Co/Gold</th>
    </tr>
    <tr>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">AP</th>
      <th style="text-align: center; border-right: 2px solid #ddd; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">AP</th>
      <th style="text-align: center; padding: 12px 20px">AP</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">AP<sub>o</sub>
</th>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">Human</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 2px solid #ddd; padding: 10px 20px">72.8</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">74.0</td>
    </tr>
    <tr>
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">OWLv2*</td>
      <td style="text-align: center; padding: 10px 20px; color: #999">29.3</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px; color: #999">43.4</td>
      <td style="text-align: center; border-right: 2px solid #ddd; padding: 10px 20px">24.6</td>
      <td style="text-align: center; padding: 10px 20px; color: #999">30.2</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px; color: #999">45.5</td>
      <td style="text-align: center; padding: 10px 20px">46.1</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">23.9</td>
      <td style="text-align: center; padding: 10px 20px">24.5</td>
    </tr>
    <tr>
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">DINO-X</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">38.5</td>
      <td style="text-align: center; border-right: 2px solid #ddd; padding: 10px 20px">21.3</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">52.4</td>
      <td style="text-align: center; padding: 10px 20px">56.0</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">22.5</td>
    </tr>
    <tr>
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">Gemini 2.5</td>
      <td style="text-align: center; padding: 10px 20px">13.4</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 2px solid #ddd; padding: 10px 20px">13.0</td>
      <td style="text-align: center; padding: 10px 20px">16.1</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">14.4</td>
    </tr>
    <tr style="border-top: 2px solid #b19c9cff">
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">SAM 3</td>
      <td style="text-align: center; padding: 10px 20px">37.2</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">48.5</td>
      <td style="text-align: center; border-right: 2px solid #ddd; padding: 10px 20px">54.1</td>
      <td style="text-align: center; padding: 10px 20px">40.6</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">53.6</td>
      <td style="text-align: center; padding: 10px 20px">56.4</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">55.7</td>
      <td style="text-align: center; padding: 10px 20px">55.7</td>
    </tr>
  </tbody>
</table>

<p style="text-align: center; margin-top: 10px; font-size: 0.9em; color: #ddd;">* Partially trained on LVIS, AP<sub>o</sub> refers to COCO-O accuracy</p>

</div>

## Video Results

<div align="center">
<table style="min-width: 80%; border: 2px solid #ddd; border-collapse: collapse">
  <thead>
    <tr>
      <th rowspan="2" style="border-right: 2px solid #ddd; padding: 12px 20px">Model</th>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">SA-V test</th>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">YT-Temporal-1B test</th>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">SmartGlasses test</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">LVVIS test</th>
      <th style="text-align: center; padding: 12px 20px">BURST test</th>
    </tr>
    <tr>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">pHOTA</th>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">pHOTA</th>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">pHOTA</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">mAP</th>
      <th style="text-align: center; padding: 12px 20px">HOTA</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">Human</td>
      <td style="text-align: center; padding: 10px 20px">53.1</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">70.5</td>
      <td style="text-align: center; padding: 10px 20px">71.2</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">78.4</td>
      <td style="text-align: center; padding: 10px 20px">58.5</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">72.3</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
    </tr>
    <tr style="border-top: 2px solid #b19c9cff">
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">SAM 3</td>
      <td style="text-align: center; padding: 10px 20px">30.3</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">58.0</td>
      <td style="text-align: center; padding: 10px 20px">50.8</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">69.9</td>
      <td style="text-align: center; padding: 10px 20px">36.4</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">63.6</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">36.3</td>
      <td style="text-align: center; padding: 10px 20px">44.5</td>
    </tr>
  </tbody>
</table>
</div>

## SA-Co Dataset

We release 2 image benchmarks, [SA-Co/Gold](scripts/eval/gold/README.md) and
[SA-Co/Silver](scripts/eval/silver/README.md), and a video benchmark
[SA-Co/VEval](scripts/eval/veval/README.md). The datasets contain images (or videos) with annotated noun phrases. Each image/video and noun phrase pair is annotated with instance masks and unique IDs of each object matching the phrase. Phrases that have no matching objects (negative prompts) have no masks, shown in red font in the figure. See the linked READMEs for more details on how to download and run evaluations on the datasets.

* HuggingFace host: [SA-Co/Gold](https://huggingface.co/datasets/facebook/SACo-Gold), [SA-Co/Silver](https://huggingface.co/datasets/facebook/SACo-Silver) and [SA-Co/VEval](https://huggingface.co/datasets/facebook/SACo-VEval)
* Roboflow host: [SA-Co/Gold](https://universe.roboflow.com/sa-co-gold), [SA-Co/Silver](https://universe.roboflow.com/sa-co-silver) and [SA-Co/VEval](https://universe.roboflow.com/sa-co-veval)

![SA-Co dataset](assets/sa_co_dataset.jpg?raw=true)

## Development

To set up the development environment:

```bash
pip install -e ".[dev,train]"
```

To format the code:

```bash
ufmt format .
```

## Contributing

See [contributing](CONTRIBUTING.md) and the
[code of conduct](CODE_OF_CONDUCT.md).

## License

This project is licensed under the SAM License - see the [LICENSE](LICENSE) file
for details.

## Acknowledgements

We would like to thank the following people for their contributions to the SAM 3 project: Alex He, Alexander Kirillov,
Alyssa Newcomb, Ana Paula Kirschner Mofarrej, Andrea Madotto, Andrew Westbury, Ashley Gabriel, Azita Shokpour,
Ben Samples, Bernie Huang, Carleigh Wood, Ching-Feng Yeh, Christian Puhrsch, Claudette Ward, Daniel Bolya,
Daniel Li, Facundo Figueroa, Fazila Vhora, George Orlin, Hanzi Mao, Helen Klein, Hu Xu, Ida Cheng, Jake Kinney,
Jiale Zhi, Jo Sampaio, Joel Schlosser, Justin Johnson, Kai Brown, Karen Bergan, Karla Martucci, Kenny Lehmann,
Maddie Mintz, Mallika Malhotra, Matt Ward, Michelle Chan, Michelle Restrepo, Miranda Hartley, Muhammad Maaz,
Nisha Deo, Peter Park, Phillip Thomas, Raghu Nayani, Rene Martinez Doehner, Robbie Adkins, Ross Girshik, Sasha
Mitts, Shashank Jain, Spencer Whitehead, Ty Toledano, Valentin Gabeur, Vincent Cho, Vivian Lee, William Ngan,
Xuehai He, Yael Yungster, Ziqi Pang, Ziyi Dou, Zoe Quake.

## Citing SAM 3

If you use SAM 3 or the SA-Co dataset in your research, please use the following BibTeX entry.

```bibtex
@misc{carion2025sam3segmentconcepts,
      title={SAM 3: Segment Anything with Concepts},
      author={Nicolas Carion and Laura Gustafson and Yuan-Ting Hu and Shoubhik Debnath and Ronghang Hu and Didac Suris and Chaitanya Ryali and Kalyan Vasudev Alwala and Haitham Khedr and Andrew Huang and Jie Lei and Tengyu Ma and Baishan Guo and Arpit Kalla and Markus Marks and Joseph Greer and Meng Wang and Peize Sun and Roman Rädle and Triantafyllos Afouras and Effrosyni Mavroudi and Katherine Xu and Tsung-Han Wu and Yu Zhou and Liliane Momeni and Rishi Hazra and Shuangrui Ding and Sagar Vaze and Francois Porcher and Feng Li and Siyuan Li and Aishwarya Kamath and Ho Kei Cheng and Piotr Dollár and Nikhila Ravi and Kate Saenko and Pengchuan Zhang and Christoph Feichtenhofer},
      year={2025},
      eprint={2511.16719},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2511.16719},
}
```
