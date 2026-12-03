# CoreX native API validation

The `tianshu` profile runs the same FastSAM3 native API and complete original SAM 3 checkpoint on Iluvatar TG-V200. This record covers inference and the HTTP interfaces in this repository; SAM 3.1 Object Multiplex and training are separate upstream workflows.

## Tested runtime

- Host: tianshu243, Ubuntu 22.04, Iluvatar TG-V200 OAM 64 GiB, physical GPU 10.
- Python 3.10.22, vendor PyTorch 2.7.1, torchvision 0.22.1, CoreX SDK 1.2.0, driver 4.3.0.
- Conda environment: `/shared/242/hujianwei/benchforge-third-party/conda/envs/fastsam3-corex`.
- Checkpoint: `/shared/242/hujianwei/benchforge-third-party/models/sam3/sam3.pt`, 3,450,062,241 bytes; 860,055,224 model parameters including the instance tracker.
- Native service: `http://127.0.0.1:8044`, Bearer authentication, batch queue capacity 256, CUDA Graph batches 1, 2 and 4.
- Original checkpoint, original model input sizes, BF16 autocast, no quantization or pruning. FP32 reference attention is divided into 256-query blocks, with TF32 disabled.

Start the native service as described in the CoreX section of the README. `/health` exposes the selected compile backend and captured graph batch sizes. The tested CoreX profile selects the Dynamo `eager` backend and performs real CUDA Graph capture/replay. The full-model Inductor path completed warmup but returned empty masks for the reference truck; it is not the selected production path. The NVIDIA profile keeps its original defaults.

## Real image inference

Input: the repository's `assets/images/truck.jpg`, 1800 by 1200 pixels.

- Text `truck`: one mask, confidence 0.86328125, 636,350 foreground pixels. Mask IoU against the same original checkpoint's explicit reference implementation was 0.9995537699.
- Text `wheel`: four masks, confidences 0.953125, 0.94921875, 0.90625 and 0.88671875.
- Positive/negative boxes with text, and visual box without text: real nonempty masks, best confidences 0.97265625 and 0.96875.
- Positive/negative points: all three original candidate masks returned. This particular ambiguous point pair had a best initial score of 0.50390625; iterative refinement using the returned logits raised the best score to 0.98828125.
- Instance box, cached image text/geometry, mask-logit refinement, OpenAI Chat Completions JSON/SSE, multipart image upload, mixed concept batches and session deletion passed.
- An actual batch of four images (`truck`, `wheel`, `truck`, `wheel`) returned all ten expected masks with the same scores as the individual requests.

## Real video inference

Input: the complete repository `assets/videos/bedroom.mp4`, 200 frames, 960 by 540 pixels, 30 FPS. No frames were removed.

- Text `bed`: the complete 200-frame clip was propagated through the native HTTP/SSE endpoint in bounded requests. All 200 frames returned a nonempty bed mask. The initial mask score was 0.9259259105.
- Text `person` detected two people. Positive/negative points created a specific instance; subsequent prompts refined its mask. A second point-seeded object was added with a distinct persistent ID. The API assigns manually registered instances a score of 1.0; that value is an object registration score, not a measured pixel-accuracy rate.
- Two point-seeded objects retained IDs 42 and 43 through a 20-frame run. Separate backward propagation returned frames 9 through 0.
- Final acceptance includes a first visual box, positive/negative box refinement, text plus boxes, actual visual-box tracking, refinement on a previously uncached frame, and instance propagation afterwards.
- Bidirectional SSE is checked with both an interior anchor and an anchor close to the end of the clip. The final adapter reserves frame slots for each direction at an interior anchor and reallocates unused boundary slots. The check requires real outputs on both sides of the anchor.
- Object removal, disconnecting an SSE client, reacquiring the same session, reset followed by fresh points, and deleting the video session are exercised against the running server.

The adapter routes point-seeded objects through the upstream instance propagation path. Text-concept tracking retains detection so new matching objects can enter the sequence. The video frames and bounded output history reside on CPU as designed by the native adapter; the model and tracker execute on GPU.

## Backend adaptations

- The SDK's real `libixml.so` management API supplies process GPU-memory accounting using the legacy process-record ABI declared by CoreX 1.2 headers.
- Connected components use CPU OpenCV's 8-connected labeling on CoreX. This is mask postprocessing, not model offload.
- Two-dimensional spatial products use equivalent elementwise multiplication to avoid an unsupported vendor integer reduction kernel.
- Fused affine/activation uses the same linear and GELU/ReLU operations on this backend.
- Reference attention uses complete keys/values and exact masks; the query partition changes workspace size, not the attention window.

## Evidence

The acceptance scripts and detailed masks/results are stored outside Git under:

`/shared/242/hujianwei/benchforge-third-party/work/model-sam-da/`

- `verify-sam3-native-full.py`: original image and complete-video acceptance.
- `verify-sam3-native-final.py`: final current-server video/session checks without repeating the already completed 200-frame propagation.
- `verify-sam3-native-bidirectional.py`: current final-process reference image and centered bidirectional acceptance.
- `sam3-native-full/report.json`: merged acceptance results and actual runtime health/metrics.
- `sam3-native-full/video-forward.json.gz`: all 200 actual frame results, including lossless COCO mask RLE.
- `sam3-native-full/video-bidirectional.json.gz`: actual two-sided propagation results.
- `sam3-native-full/video-bidirectional-centered.json.gz`: 20 nonempty, unique frame outputs from an interior anchor.
- `sam3-native-full/native-video-contact.jpg`: frames 0, 100 and 199 beside their actual bed masks.

The interface retains its explicit resource limits: at most 16 images in an API request, 16 megapixels per image/frame, 300 frames per uploaded video, 16 tracked objects, and 120 output frames per propagation call. Full clips are covered by successive propagation requests. These are functional acceptance results; concurrent service capacity depends on replica count and workload.
