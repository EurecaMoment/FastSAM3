# FastSAM3 Inference API

The service listens on `http://127.0.0.1:8034` by default. Set the `SAM3_API_KEY` environment variable and send `Authorization: Bearer <key>` on API requests. `/health`, `/healthz`, `/docs`, and `/openapi.json` are public for health checks and schema discovery.

Install with `bash scripts/setup_api.sh`, then launch with `bash scripts/start_api.sh`. The launcher activates Conda and loads the repository's `.env` without needing Slurm or a service manager. `--check` checks dependencies, the local checkpoint path, and a small compiled CUDA kernel on the selected GPU without loading model weights. See the [deployment instructions](../README.md#bash--conda-deployment) for checkpoint download and configuration.

## OpenAI Chat Completions

`POST /v1/chat/completions` accepts an OpenAI-style user message containing a text prompt and a base64 image data URL. Remote HTTP(S) image URLs are not fetched. The response content is JSON with a `results` array containing detections, scores, boxes, and COCO RLE masks. SAM3 does not generate text tokens; `usage` is zeroed rather than estimated.

Image prompts use pixel coordinates in the original image. Text segmentation supports up to 16 images per request. Geometry and interactive predictions support one image per request.

Use `extra_body` with the OpenAI SDK to select non-text tasks:

```python
# Text plus positive/negative boxes. Labels are true for positive boxes.
extra_body={"task": "geometry", "boxes_xyxy": [[100, 140, 980, 700]], "box_labels": [True]}

# Interactive instance prediction. Point label 1 is foreground; 0 is background.
extra_body={
    "task": "interactive",
    "point_coords": [[500, 400], [20, 20]],
    "point_labels": [1, 0],
    "multimask_output": True,
    "return_mask_logits": True,
}
```

`stream=true` uses standard Chat Completions SSE. The completed segmentation is returned as a content chunk after inference; it is not token-by-token generation.

## Image Sessions

Use a session to reuse image features while changing text, box, or point prompts:

1. `POST /v1/interactive/sessions` with `{"image_base64":"..."}`. The response contains an `id`.
2. `POST /v1/interactive/sessions/{id}/segment` with `{"prompt":"wheel"}` or `{"boxes_xyxy":[[x0,y0,x1,y1]],"box_labels":[true]}`.
3. `POST /v1/interactive/sessions/{id}/predict` with `{"point_coords":[[x,y]],"point_labels":[1],"return_mask_logits":true}`. Points and boxes use original-image pixel coordinates. An optional `mask_input` refines a prior mask.
4. `DELETE /v1/interactive/sessions/{id}` to release the session.

Each prediction submits the complete current set of positive and negative points. `multimask_output=true` returns up to three candidates; use the candidate score to select one. Logits are omitted unless `return_mask_logits=true`.

## Video Sessions

1. `POST /v1/videos` with multipart field `file` containing an MP4, MOV, AVI, or MKV video.
2. `POST /v1/videos/{id}/prompts` with a text prompt, for example `{"frame_index":0,"text":"person"}`.
3. Box prompts use normalized XYWH coordinates, for example `{"frame_index":0,"boxes_xywh":[[0.1,0.2,0.3,0.4]],"box_labels":[1]}`. Text and boxes can be sent together. Box label `1` is positive and `0` is negative; submit the complete current box set. A text/box request starts a new semantic tracking state, while points refine or add persistent object ids.
4. Point prompts use normalized coordinates and an object id, for example `{"frame_index":3,"points":[[0.5,0.6]],"point_labels":[1],"obj_id":42}`. Existing ids refine an object; a new id adds one. Point prompts are sent separately from text/box prompts.
5. `POST /v1/videos/{id}/propagate` with `{"direction":"forward","start_frame_index":0,"max_frames":120,"stream":true}`. Direction may be `forward`, `backward`, or `both`. `max_frames` limits the total frames returned by one request. With `both`, an interior start reserves output slots for each direction; a boundary passes unused slots to the other direction. The start frame appears once.
6. Streaming responses emit one `data: {...}` SSE event per frame and finish with `data: [DONE]`. Set `stream=false` for one JSON response. Disconnecting a stream stops propagation and releases the session lock.
7. `DELETE /v1/videos/{id}/objects/{object_id}` removes an object; `POST /v1/videos/{id}/reset` clears prompts and tracking state; `DELETE /v1/videos/{id}` releases the session and uploaded file.

### SAM 3.1 selection and continuation

Set `SAM3_VIDEO_MODEL_VERSION=sam3.1` and an absolute `SAM3_VIDEO_CHECKPOINT` path
before starting a separate service process. The image checkpoint remains the
SAM 3 checkpoint passed with `--model`. `video.model_version` in capabilities
identifies the selected video predictor. Text, positive/negative boxes, points,
object removal and bidirectional propagation use the same endpoints above.
The upstream Multiplex predictor does not support a binary `add_mask` prompt.

Point coordinates belong to their specified frame. For sequential continuation,
start at the frame after the last returned frame. In the bidirectional lifecycle
check, the last returned frame was 0; after deleting object 42, forward frames
1 through 3 retained object 43. The API's score 1.0 for manually registered
instances is the upstream object registration score, not a pixel-accuracy rate.

## Other Endpoints

| Method and path | Description |
| --- | --- |
| `GET /v1/models` | List the served model |
| `GET /v1/models/{model_id}` | Get a served model |
| `GET /v1/capabilities` | Inspect enabled tasks, limits, and runtime status |
| `POST /v1/segment` | JSON text or text-plus-box image segmentation |
| `POST /v1/segment-batch` | Segment up to 16 images |
| `POST /v1/segment-file` | Multipart image upload for text segmentation |
| `GET /metrics` | Batch, queue, session, and GPU memory counters |

## Limits and Runtime

- Images are limited to 8 MiB and 16 megapixels; text prompts to 256 characters; and each request to 32 points or boxes.
- Text/box segmentation returns at most 200 detections per image.
- Up to 8 interactive image sessions are retained for 900 seconds of inactivity.
- One video session is retained at a time for up to 1800 seconds of inactivity. Uploads are limited to 256 MiB, 300 frames, and 16 tracked objects. One propagation request returns up to 120 frames.
- The default process memory ceiling is 37 decimal GB. The actual PyTorch caching-allocator budget is further bounded by GPU capacity and `SAM3_GPU_MEMORY_FRACTION`.
- Invalid inputs return HTTP 400; busy sessions 409; capacity limits 429; and CUDA workspace failures 503. Error responses include an OpenAI-style `error` object.

The service uses BF16 autocast, `torch.compile`, CUDA Graph batching, text-feature caching, uint8 host-to-device image transfer, fused normalization, image-feature reuse, and shared image/video weights. The default SAM 3 backend keeps video frames on CPU and cached masks in lossless RLE. SAM 3.1 Multiplex currently keeps its bounded normalized video tensor on GPU; longer clips offload tracker history to CPU. Its video execution is eager, while image requests retain CUDA Graphs. Throughput depends on GPU, batch size, image dimensions, prompt count, and video length; validate settings on the target host.
