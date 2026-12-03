# SAM 3.1 Multiplex on CoreX

The dedicated native API runs on tianshu243 physical GPU 6 at
`http://127.0.0.1:8046`. Existing SAM 3.0 services on both nodes remain available
on 8044. The source uses the official `build_sam3_predictor(version="sam3.1")`
and `Sam3MultiplexVideoPredictor` request/stream dispatch APIs.

## Model and execution

- Complete published `sam3.1_multiplex.pt`: 3,502,755,717 bytes, assembled from
  all 418 validated HTTP byte ranges. No model quantization or pruning.
- Loaded video model: 873,185,516 parameters. Original 1008 input size,
  BF16 autocast, complete FP32 reference attention in 256-query blocks, real RoPE.
- CoreX 1.2.0 / vendor Torch 2.7.1 / Python 3.10 on TG-V200 64 GiB.
- Video compilation and FA3 are disabled in this profile. The separate image
  engine retains its SAM 3.0 checkpoint and a real batch-1 CUDA Graph.
- No image/video parameter sharing across checkpoint versions.
- Detection frame batch is 4; Multiplex bucket capacity and API object limit
  are 16. The original 16-frame detection prefetch exceeded the selected 32 GiB
  allocator budget with reference attention. Frame batching changes workspace
  size without changing model resolution, object channels or precision.

## Actual native API acceptance

Input: the complete repository `assets/videos/bedroom.mp4`, 200 frames,
960 by 540 pixels at 30 FPS, without dropping any source frames.

- Native text `person` returned two masks, scores 0.9569892287 and 0.9493671060.
- All 200 frames returned nonempty tracking results; 199 frames contained both
  persistent object IDs 0 and 1. ID 0 appeared in 199 frames, ID 1 in all 200.
- Text `bed`, a visual box, and text plus positive/negative boxes passed.
- New positive/negative point instances, same-object refinement, adding a second
  instance and refinement on a previously uncached frame returned real masks.
- Point-seeded forward tracking, backward tracking and genuine two-sided SSE
  passed. An anchor of 10 with a 20-frame budget produced 10 through 19 followed
  by 9 through 0, without duplicate frame indices.
- After removing object 42, sequential frames 1 through 3 returned only 43.
  Reset and session deletion then passed. A diagnostic jump directly from the
  reverse endpoint 0 to frame 20 produced empty masks at the default threshold;
  that is not treated as evidence of successful sequential continuation.
- An image request submitted while Multiplex video inference was active returned
  the correct SAM 3.0 truck mask: score 0.86328125, reference IoU 0.9995537699.
  Its 2.87-second HTTP time included queueing behind video work.

The long-video result is preserved independently of the short interaction and
lifecycle checks. Point coordinates must refer to the actual prompted frame;
raw results from a diagnostic that reused frame-0 coordinates at frame 5 are
retained alongside a separate check using coordinates on the actual target.
Neither point test changes the default model output threshold. Manual-object
score 1.0 is an upstream registration score, not measured segmentation accuracy.

## Required adapter fixes

1. Filter state-init keyword arguments against the model signature. The unified
   predictor passed a state-offload argument that Multiplex's outer model does
   not accept.
2. Match the inclusive propagation endpoint with the exclusive batched-detector
   slice endpoint. Previously the last requested frame had an empty feature batch.
3. Preserve a supplied refined mask when a frame has no previous semantic cache.
4. Continue bounded semantic propagation on uncached frames and track registered
   point instances across bounded requests through the official dispatcher.
5. End the predictor constructor's lifetime autocast and use a scope around each
   actual GPU call/yield, so image and video requests can safely share an owner
   thread. Reset TF32 settings after the official constructor.

## Capacity and artifacts

The service defaults to one active video session, a 256 MiB upload limit,
300 frames per video, 16 objects, and 120 output frames per propagation request.
Long clips use sequential requests. The full normalized frame tensor resides on
GPU in this adapter; tracker history for clips longer than 120 frames is stored
on CPU. This is a bounded API, not an unlimited-duration streaming service.
The latest accepted run sampled a process-memory peak of 19,071,500,288 bytes
through the real IXML provider with no monitor error. These are functional checks;
large simultaneous video workloads require replicas and capacity measurements.

Runtime launcher:
`/shared/242/hujianwei/benchforge-third-party/runtime/sam3-da3/start-sam31-native-243.sh`

Detailed evidence:
`/shared/242/hujianwei/benchforge-third-party/work/sam31-multiplex/`

- `assembly.json`: completed byte-range assembly.
- `acceptance/report.json`: native API acceptance and actual health/memory data.
- `acceptance/person-complete-video.json.gz`: all 200 real frame results and COCO RLE masks.
- `acceptance/video-contact.jpg`: verified original/mask pairs at frames 0, 100 and 199.
- `verify-native.py`: full acceptance driver.
- `verify-final-session.py`: short interaction/lifecycle continuation check.
- `frame-specific-points/`: separate prompt-coordinate quality measurement.
- `interleaved-image/report.json`: image inference with Multiplex already active.

In a separate point-only test, clicks on both subjects in frame 0 returned both
objects in 2 of 20 frames at the default threshold. The 199-of-200 result above
uses a text prompt. See `initial-only-points/report.json` for the per-object counts.
