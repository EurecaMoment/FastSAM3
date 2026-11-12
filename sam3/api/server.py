"""OpenAI-compatible FastSAM3 segmentation and tracking server."""
import argparse
import asyncio
import base64
import contextlib
import io
import json
import logging
import os
import secrets
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import anyio
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field
from pycocotools import mask as coco_mask
from torchvision.transforms import v2
from starlette.responses import StreamingResponse

from .config import VIDEO_DIR

LOG = logging.getLogger('sam3-api')
BATCH_SIZE = int(os.getenv('SAM3_BATCH_SIZE', '32'))
BATCH_WAIT = float(os.getenv('SAM3_BATCH_WAIT_MS', '8')) / 1000
CAPACITY = int(os.getenv('SAM3_CAPACITY', '256'))
REQUEST_TIMEOUT = float(os.getenv('SAM3_REQUEST_TIMEOUT', '120'))
API_KEY = os.environ.get('SAM3_API_KEY', '')
MODEL_NAME = os.getenv('SAM3_MODEL_NAME', 'sam3')
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 4096 * 4096
MAX_REQUEST_BYTES = 272 * 1024 * 1024
MAX_VIDEO_BYTES = 256 * 1024 * 1024
MAX_INTERACTIVE_SESSIONS = 8
INTERACTIVE_SESSION_TTL = 900
MAX_VIDEO_SESSIONS = 1
MAX_VIDEO_SESSION_TTL = 1800
MAX_VIDEO_PROPAGATION_FRAMES = 120
VIDEO_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class InputImage(BaseModel):
    model_config = ConfigDict(extra='forbid')
    image_base64: str
    prompt: str = Field(default='', max_length=256)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    max_detections: int = Field(default=100, ge=1, le=200)
    boxes_xyxy: list[list[float]] | None = Field(default=None, max_length=32)
    box_labels: list[bool] | None = None


class BatchInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    images: list[InputImage] = Field(min_length=1, max_length=16)


@dataclass
class Job:
    tensor: torch.Tensor
    size: tuple
    prompt: str
    threshold: float
    max_detections: int
    future: asyncio.Future
    queued: float


def decode_image_pil(raw):
    if isinstance(raw, str):
        if len(raw) > MAX_BYTES * 4 // 3 + 128:
            raise ValueError('Image exceeds 8 MiB')
        if raw.startswith('data:'):
            if ',' not in raw:
                raise ValueError('Invalid image data URL')
            raw = raw.split(',', 1)[1]
        raw = base64.b64decode(raw, validate=True)
    if len(raw) > MAX_BYTES:
        raise ValueError('Image exceeds 8 MiB')
    with Image.open(io.BytesIO(raw)) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError('Image exceeds 16 megapixels')
        return ImageOps.exif_transpose(image).convert('RGB').copy()


def decode_image(raw):
    image = decode_image_pil(raw)
    size = image.size
    # Match Sam3Processor's tensor resize/normalization, on CPU before admission to GPU.
    tensor = v2.functional.to_image(image)
    tensor = v2.functional.resize(tensor, [1008, 1008])
    return tensor, size


def encode_results(result):
    masks = result.pop('_masks')
    detections = []
    for mask, score, box in zip(masks, result.pop('_scores'), result.pop('_boxes')):
        rle = coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8))
        rle['counts'] = rle['counts'].decode('ascii')
        if box is None:
            x, y, width, height = coco_mask.toBbox(rle).tolist()
            box = [x, y, x + width, y + height]
        elif isinstance(box, np.ndarray):
            box = box.tolist()
        detections.append({'score': float(score), 'box_xyxy': box, 'mask_rle': rle})
    result['detections'] = detections
    return result


from .optimized_engine import Engine


class ChatInput(BaseModel):
    model: str = 'sam3'
    messages: list[dict] = Field(min_length=1)
    stream: bool = False
    threshold: float = Field(default=0.5, ge=0, le=1)
    max_detections: int = Field(default=100, ge=1, le=200)
    task: Literal['text', 'geometry', 'interactive'] = 'text'
    boxes_xyxy: list[list[float]] | None = Field(default=None, max_length=32)
    box_labels: list[bool] | None = None
    point_coords: list[list[float]] | None = Field(default=None, max_length=32)
    point_labels: list[int] | None = None
    box_xyxy: list[float] | None = None
    mask_input: list | None = None
    multimask_output: bool = True
    return_mask_logits: bool = False
    # Common OpenAI SDK generation fields are accepted for transport compatibility.
    # SAM3 returns segmentation results and does not generate language tokens.
    model_config = ConfigDict(extra='ignore')


class InteractiveSessionInput(BaseModel):
    image_base64: str


class InteractivePromptInput(BaseModel):
    point_coords: list[list[float]] | None = Field(default=None, max_length=32)
    point_labels: list[int] | None = None
    box_xyxy: list[float] | None = None
    mask_input: list | None = None
    multimask_output: bool = True
    return_mask_logits: bool = False


class CachedSegmentInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    prompt: str = Field(default='', max_length=256)
    boxes_xyxy: list[list[float]] | None = Field(default=None, min_length=1, max_length=32)
    box_labels: list[bool] | None = None
    threshold: float = Field(default=0.5, ge=0, le=1)
    max_detections: int = Field(default=100, ge=1, le=200)


class VideoPromptInput(BaseModel):
    frame_index: int = Field(default=0, ge=0)
    text: str | None = Field(default=None, min_length=1, max_length=256)
    boxes_xywh: list[list[float]] | None = Field(default=None, max_length=32)
    box_labels: list[int] | None = None
    points: list[list[float]] | None = Field(default=None, max_length=32)
    point_labels: list[int] | None = None
    obj_id: int | None = Field(default=None, ge=0)


class VideoPropagationInput(BaseModel):
    direction: Literal['forward', 'backward', 'both'] = 'forward'
    start_frame_index: int | None = Field(default=None, ge=0)
    max_frames: int = Field(default=120, ge=1, le=MAX_VIDEO_PROPAGATION_FRAMES)
    stream: bool = True


class Service:
    def __init__(self):
        self.queue = asyncio.Queue(maxsize=CAPACITY)
        self.gpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='gpu-owner')
        self.cpu_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix='image-io')
        self.engine = None
        self.ready = False
        self.active = 0
        self.completed = 0
        self.failed = 0
        self.rejected = 0
        self.encoding_slots = asyncio.Semaphore(2)
        self.encoding_tasks = set()
        self.interactive_sessions = OrderedDict()
        self.video_engine = None
        self.video_sessions = {}
        self.video_lock = asyncio.Lock()
        self.video_session_lock = asyncio.Lock()
        self.video_reserved = False
        self.video_upload_semaphore = asyncio.Semaphore(2)
        self.active_gpu_requests = 0
        self.interactive_reserved = 0

    def expire_interactive_sessions(self):
        cutoff = time.time() - INTERACTIVE_SESSION_TTL
        expired = [
            session_id for session_id, session in self.interactive_sessions.items()
            if session['last_used'] < cutoff and not session.get('active', 0)
        ]
        for session_id in expired:
            self.interactive_sessions.pop(session_id, None)

    def get_video_engine(self):
        if self.video_engine is None:
            from .video_engine import VideoEngine
            self.video_engine = VideoEngine(self.engine)
        return self.video_engine

    async def run_gpu(self, function, *args, **kwargs):
        if not self.ready:
            raise HTTPException(503, 'Model is warming up')
        if self.active_gpu_requests >= 16:
            raise HTTPException(429, 'GPU request capacity reached; retry later', headers={'Retry-After': '1'})
        self.active_gpu_requests += 1
        loop = asyncio.get_running_loop()
        def execute():
            try:
                return function(*args, **kwargs)
            finally:
                self.engine.update_memory()
        future = loop.run_in_executor(self.gpu_pool, execute)
        # A disconnected HTTP request must not release session ownership while
        # its CUDA work is still running in the owner thread.
        try:
            try:
                return await asyncio.shield(future)
            except asyncio.CancelledError:
                with anyio.CancelScope(shield=True):
                    with contextlib.suppress(Exception):
                        await asyncio.shield(future)
                raise
        except torch.cuda.OutOfMemoryError as exc:
            await loop.run_in_executor(self.gpu_pool, torch.cuda.empty_cache)
            raise HTTPException(503, 'GPU workspace is full; close idle sessions or retry') from exc
        finally:
            self.active_gpu_requests -= 1

    async def geometry(self, raw, prompt, boxes, labels, threshold, max_detections):
        if not boxes:
            raise HTTPException(400, 'Geometry segmentation requires 1-32 boxes_xyxy')
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        image = await loop.run_in_executor(self.cpu_pool, decode_image_pil, raw)
        result = await self.run_gpu(self.engine.infer_geometry, image, prompt, boxes,
                                    labels if labels is not None else [True] * len(boxes),
                                    threshold, max_detections)
        result['results'] = await asyncio.gather(*(
            loop.run_in_executor(self.cpu_pool, encode_results, row) for row in result['results']))
        result['server_total_ms'] = round((time.perf_counter() - started) * 1000, 2)
        return result

    async def cleanup_video_sessions(self, all_sessions=False):
        cutoff = time.time() - MAX_VIDEO_SESSION_TTL
        async with self.video_session_lock:
            expired = [session for session in self.video_sessions.values()
                       if not session['busy'] and (all_sessions or session['last_used'] < cutoff)]
            for session in expired:
                session['busy'] = True
        for session in expired:
            try:
                await asyncio.get_running_loop().run_in_executor(self.gpu_pool, self.video_engine.close, session)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(session['path'])
                async with self.video_session_lock:
                    self.video_sessions.pop(session['id'], None)

    async def cleanup_sessions(self):
        while True:
            await asyncio.sleep(30)
            self.expire_interactive_sessions()
            await self.cleanup_video_sessions()

    async def finish_results(self, jobs, results):
        loop = asyncio.get_running_loop()
        try:
            results = await asyncio.gather(*(loop.run_in_executor(self.cpu_pool, encode_results, r) for r in results))
            for job, result in zip(jobs, results):
                if not job.future.done():
                    job.future.set_result(result)
                    self.completed += 1
        except Exception:
            LOG.exception('Result encoding failed')
            self.failed += len(jobs)
            for job in jobs:
                if not job.future.done():
                    job.future.set_exception(RuntimeError('Result encoding failed'))
        finally:
            self.encoding_slots.release()

    async def worker(self):
        loop = asyncio.get_running_loop()
        while True:
            first = await self.queue.get()
            jobs = [first]
            deadline = loop.time() + BATCH_WAIT
            while len(jobs) < BATCH_SIZE:
                try:
                    jobs.append(self.queue.get_nowait())
                except asyncio.QueueEmpty:
                    left = deadline - loop.time()
                    if left <= 0:
                        break
                    try:
                        jobs.append(await asyncio.wait_for(self.queue.get(), left))
                    except asyncio.TimeoutError:
                        break
            live = [j for j in jobs if not j.future.cancelled()]
            try:
                if live:
                    await self.encoding_slots.acquire()
                    try:
                        results = await loop.run_in_executor(self.gpu_pool, self.engine.infer, live)
                    except BaseException:
                        self.encoding_slots.release()
                        raise
                    encoding = asyncio.create_task(self.finish_results(live, results))
                    self.encoding_tasks.add(encoding)
                    encoding.add_done_callback(self.encoding_tasks.discard)
            except Exception as exc:
                LOG.exception('Inference batch failed')
                self.failed += len(live)
                for job in live:
                    if not job.future.done():
                        job.future.set_exception(RuntimeError('Inference failed; inspect service logs'))
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    await loop.run_in_executor(self.gpu_pool, torch.cuda.empty_cache)
            finally:
                for _ in jobs:
                    self.queue.task_done()

    async def submit(self, items):
        if not self.ready:
            raise HTTPException(503, 'Model is warming up')
        if any(not 1 <= len(item[1].strip()) <= 256 for item in items):
            raise HTTPException(400, 'Text segmentation requires a prompt of 1-256 characters')
        if self.active + len(items) > CAPACITY:
            self.rejected += len(items)
            raise HTTPException(429, 'Inference capacity reached; retry later', headers={'Retry-After': '1'})
        self.active += len(items)
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        futures = []
        try:
            decoded = await asyncio.gather(*(loop.run_in_executor(self.cpu_pool, decode_image, item[0]) for item in items))
            for item, (tensor, size) in zip(items, decoded):
                future = loop.create_future()
                futures.append(future)
                self.queue.put_nowait(Job(tensor, size, item[1], item[2], item[3], future, time.perf_counter()))
            results = await asyncio.wait_for(asyncio.gather(*futures), timeout=REQUEST_TIMEOUT)
            return {'results': results, 'server_total_ms': round((time.perf_counter()-started)*1000, 2)}
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, str(exc)) from exc
        except asyncio.TimeoutError as exc:
            raise HTTPException(504, 'Inference queue timeout') from exc
        except RuntimeError as exc:
            raise HTTPException(500, str(exc)) from exc
        finally:
            for f in futures:
                if not f.done():
                    f.cancel()
            self.active -= len(items)


svc = Service()


@contextlib.asynccontextmanager
async def lifespan(app):
    loop = asyncio.get_running_loop()
    svc.engine = await loop.run_in_executor(svc.gpu_pool, Engine)
    await loop.run_in_executor(svc.gpu_pool, svc.engine.warmup)
    worker = asyncio.create_task(svc.worker())
    janitor = asyncio.create_task(svc.cleanup_sessions())
    svc.ready = True
    LOG.warning(
        'FastSAM3 ready: batch=%s capacity=%s compiled_backbone=%s',
        BATCH_SIZE,
        CAPACITY,
        svc.engine.compiled_backbone,
    )
    yield
    svc.ready = False
    janitor.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await janitor
    worker.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await worker
    await asyncio.gather(*svc.encoding_tasks, return_exceptions=True)
    await svc.cleanup_video_sessions(all_sessions=True)
    svc.interactive_sessions.clear()
    await loop.run_in_executor(svc.gpu_pool, svc.engine.close)
    svc.gpu_pool.shutdown(wait=True)
    svc.cpu_pool.shutdown(wait=True)


app = FastAPI(title='FastSAM3 Segmentation and Tracking API', version='2.1.0', lifespan=lifespan, description='OpenAI-compatible SAM3 text segmentation plus box and point prompts, mask refinement, and bounded video tracking sessions.')


def error_response(status, message, headers=None):
    return JSONResponse(status_code=status, headers=headers, content={
        'error': {'message': str(message), 'type': 'invalid_request_error' if status < 500 else 'server_error',
                  'param': None, 'code': status}, 'detail': message})


@app.exception_handler(StarletteHTTPException)
async def http_error(request, exc):
    return error_response(exc.status_code, exc.detail, exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    # Do not echo base64 uploads in error payloads.
    detail = [{'loc': list(e['loc']), 'msg': e['msg'], 'type': e['type']} for e in exc.errors()]
    return error_response(400, detail)


@app.exception_handler(ValueError)
@app.exception_handler(OSError)
@app.exception_handler(Image.DecompressionBombError)
async def input_error(request, exc):
    return error_response(400, str(exc))


@app.exception_handler(Exception)
async def internal_error(request, exc):
    LOG.error('Unhandled request failure', exc_info=(type(exc), exc, exc.__traceback__))
    return error_response(500, 'Inference failed; inspect service logs')


@app.middleware('http')
async def access(request: Request, call_next):
    if request.url.path not in ['/health', '/healthz', '/docs', '/openapi.json', '/redoc'] and API_KEY:
        supplied = request.headers.get('authorization', '').removeprefix('Bearer ')
        if not secrets.compare_digest(supplied, API_KEY):
            return error_response(401, 'Bearer API key required')
    if request.method == 'POST':
        # Bound concurrent request bodies before multipart/JSON parsing.
        if getattr(app.state, 'requests', 0) >= CAPACITY:
            return error_response(429, 'Request capacity reached', {'Retry-After': '1'})
        length = request.headers.get('content-length', '0')
        if not length.isdecimal():
            return error_response(400, 'Invalid Content-Length header')
        if int(length) > MAX_REQUEST_BYTES:
            return error_response(413, 'Request body exceeds the service limit')
        app.state.requests = getattr(app.state, 'requests', 0) + 1
        total = 0
        original_receive = request._receive
        async def bounded_receive():
            nonlocal total
            message = await original_receive()
            total += len(message.get('body', b''))
            if total > MAX_REQUEST_BYTES:
                raise HTTPException(413, 'Request body exceeds the service limit')
            return message
        request._receive = bounded_receive
        try:
            return await call_next(request)
        finally:
            app.state.requests -= 1
    return await call_next(request)


@app.get('/healthz')
@app.get('/health')
async def health():
    return {
        'ready': svc.ready,
        'model': 'SAM3',
        'gpu': 0,
        'version': '2.1.0',
        'capabilities': ['text', 'box', 'point', 'mask_refinement', 'video_tracking'],
        'video_model_loaded': svc.video_engine is not None,
        'active_gpu_requests': svc.active_gpu_requests,
    }


@app.get('/metrics')
async def metrics():
    svc.expire_interactive_sessions()
    return {
        'ready': svc.ready,
        'active_images': svc.active,
        'queue_images': svc.queue.qsize(),
        'completed_images': svc.completed,
        'failed_images': svc.failed,
        'rejected_images': svc.rejected,
        'capacity_images': CAPACITY,
        'max_batch_size': BATCH_SIZE,
        'precision': 'bfloat16 autocast',
        'compiled': True,
        'cuda_graphs': True,
        'graph_buckets': list(svc.engine.graphs) if svc.engine else [],
        'model_resolution': 1008,
        'gpu_uuid': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'gpu_memory': svc.engine.memory if svc.engine else {},
        'last_batch_ms': round(svc.engine.last_ms, 2) if svc.engine else 0,
        'interactive_sessions': len(svc.interactive_sessions),
        'video_sessions': len(svc.video_sessions),
        'video_model_loaded': svc.video_engine is not None,
        'video_shared_parameter_bytes': svc.video_engine.shared_parameter_bytes if svc.video_engine else 0,
        'active_gpu_requests': svc.active_gpu_requests,
        'input_transfer_dtype': 'uint8',
        'real_rotary_encoding': os.getenv('SAM3_REAL_ROPE', '1') == '1',
        'static_bf16_backbone_weights': os.getenv('SAM3_STATIC_BF16_WEIGHTS', '0') == '1',
        'compiled_backbone': svc.engine.compiled_backbone if svc.engine else False,
    }


@app.get('/v1/models')
async def models():
    return {'object': 'list', 'data': [{'id': MODEL_NAME, 'object': 'model', 'created': 1791849600, 'owned_by': 'local', 'root': 'SAM3', 'parent': None, 'capabilities': ['text', 'box', 'point', 'mask_refinement', 'video_tracking']}]}


@app.get('/v1/models/{model_id}')
async def retrieve_model(model_id: str):
    if model_id != MODEL_NAME:
        raise HTTPException(404, f'Model {model_id!r} not served')
    return (await models())['data'][0]


@app.get('/v1/capabilities')
async def capabilities():
    from .video_engine import MAX_VIDEO_FRAMES, MAX_VIDEO_OBJECTS
    return {'object': 'sam3.capabilities', 'model': MODEL_NAME,
            'image': {'tasks': ['text', 'geometry', 'interactive'], 'coordinates': 'pixels',
                      'max_images_per_request': 16, 'max_image_bytes': MAX_BYTES,
                      'max_pixels': MAX_PIXELS, 'max_sessions': MAX_INTERACTIVE_SESSIONS,
                      'session_ttl_seconds': INTERACTIVE_SESSION_TTL,
                      'mask_input': 'one low-resolution logit mask returned by a prior prediction'},
            'video': {'coordinates': 'normalized [0,1]', 'box_format': 'xywh',
                      'max_upload_bytes': MAX_VIDEO_BYTES, 'max_frames': MAX_VIDEO_FRAMES,
                      'max_tracked_objects': MAX_VIDEO_OBJECTS, 'max_sessions': MAX_VIDEO_SESSIONS,
                      'session_ttl_seconds': MAX_VIDEO_SESSION_TTL,
                      'max_frames_per_propagation': MAX_VIDEO_PROPAGATION_FRAMES,
                      'directions': ['forward', 'backward', 'both'], 'streaming': 'SSE'}}


@app.post('/v1/chat/completions')
async def chat_completions(data: ChatInput):
    if data.model != MODEL_NAME:
        raise HTTPException(404, f'Model {data.model!r} not served; use {MODEL_NAME!r}')
    message = next((m for m in reversed(data.messages) if m.get('role') == 'user'), None)
    if not message or not isinstance(message.get('content'), list):
        raise HTTPException(400, 'Provide a user message with text and image_url content parts')
    texts, images = [], []
    for part in message['content']:
        if not isinstance(part, dict):
            raise HTTPException(400, 'Content parts must be objects')
        if part.get('type') == 'text':
            texts.append(str(part.get('text', '')))
        elif part.get('type') == 'image_url':
            field = part.get('image_url', {})
            url = field.get('url') if isinstance(field, dict) else None
            if not isinstance(url, str) or not url.startswith('data:image/') or ';base64,' not in url:
                raise HTTPException(400, 'image_url.url must be a data:image/...;base64,... URL')
            images.append(url)
        else:
            raise HTTPException(400, 'Supported content types: text, image_url')
    prompt = ' '.join(texts).strip()
    if len(prompt) > 256:
        raise HTTPException(400, 'Text prompt exceeds 256 characters')
    task = data.task
    if data.box_labels is not None and data.boxes_xyxy is None:
        raise HTTPException(400, 'box_labels requires boxes_xyxy')
    if data.point_labels is not None and data.point_coords is None:
        raise HTTPException(400, 'point_labels requires point_coords')
    if data.boxes_xyxy is not None and any(value is not None for value in
            [data.point_coords, data.point_labels, data.box_xyxy, data.mask_input]):
        raise HTTPException(400, 'Use geometry boxes_xyxy or interactive point/box/mask prompts in a request')
    if task == 'text' and (data.point_coords is not None or data.box_xyxy is not None or data.mask_input is not None):
        task = 'interactive'
    elif task == 'text' and data.boxes_xyxy is not None:
        task = 'geometry'
    if not 1 <= len(images) <= 16:
        raise HTTPException(400, 'Require 1–16 images')
    if task == 'text':
        if not 1 <= len(prompt) <= 256:
            raise HTTPException(400, 'A text prompt of 1–256 characters is required')
        result = await svc.submit([(raw, prompt, data.threshold, data.max_detections) for raw in images])
    else:
        if len(images) != 1:
            raise HTTPException(400, 'Geometry and interactive tasks accept one image per request')
        loop = asyncio.get_running_loop()
        if task == 'geometry':
            if not data.boxes_xyxy:
                raise HTTPException(400, 'Geometry task requires boxes_xyxy')
            result = await svc.geometry(images[0], prompt, data.boxes_xyxy,
                                        data.box_labels, data.threshold, data.max_detections)
        else:
            image = await loop.run_in_executor(svc.cpu_pool, decode_image_pil, images[0])
            started = time.perf_counter()
            row = await svc.run_gpu(
                svc.engine.infer_interactive,
                    image,
                    point_coords=data.point_coords,
                    point_labels=data.point_labels,
                    box_xyxy=data.box_xyxy,
                    mask_input=data.mask_input,
                    multimask_output=data.multimask_output,
                    return_mask_logits=data.return_mask_logits,
            )
            row = await loop.run_in_executor(svc.cpu_pool, encode_results, row)
            result = {'results': [row], 'server_total_ms': round((time.perf_counter()-started)*1000, 2)}
    completion_id = 'chatcmpl-' + uuid.uuid4().hex
    created = int(time.time())
    content = json.dumps(result, ensure_ascii=False, separators=(',', ':'))
    if data.stream:
        async def chunks():
            for delta, finish in [({'role': 'assistant'}, None), ({'content': content}, None), ({}, 'stop')]:
                chunk = {'id': completion_id, 'object': 'chat.completion.chunk', 'created': created,
                         'model': MODEL_NAME, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
                yield 'data: ' + json.dumps(chunk, separators=(',', ':')) + '\n\n'
            yield 'data: [DONE]\n\n'
        return StreamingResponse(chunks(), media_type='text/event-stream')
    return {
        'id': completion_id,
        'object': 'chat.completion',
        'created': created,
        'model': MODEL_NAME,
        'choices': [{
            'index': 0,
            'message': {
                'role': 'assistant',
                'content': content,
            },
            'finish_reason': 'stop',
        }],
    }


@app.post('/v1/interactive/sessions')
async def create_interactive_session(data: InteractiveSessionInput):
    svc.expire_interactive_sessions()
    if len(svc.interactive_sessions) + svc.interactive_reserved >= MAX_INTERACTIVE_SESSIONS:
        raise HTTPException(429, 'Interactive session capacity reached; close an idle session first')
    svc.interactive_reserved += 1
    loop = asyncio.get_running_loop()
    try:
        image = await loop.run_in_executor(svc.cpu_pool, decode_image_pil, data.image_base64)
        state = await svc.run_gpu(svc.engine.create_interactive_image_state, image)
        session_id = uuid.uuid4().hex
        svc.interactive_sessions[session_id] = {
            'state': state, 'created_at': time.time(), 'last_used': time.time(), 'active': 0,
        }
    finally:
        svc.interactive_reserved -= 1
    return {
        'id': session_id,
        'object': 'sam3.interactive_session',
        'model': MODEL_NAME,
        'width': state['width'],
        'height': state['height'],
        'expires_in_seconds': INTERACTIVE_SESSION_TTL,
    }


@app.post('/v1/interactive/sessions/{session_id}/predict')
async def predict_interactive_session(session_id: str, data: InteractivePromptInput):
    svc.expire_interactive_sessions()
    session = svc.interactive_sessions.get(session_id)
    if session is None:
        raise HTTPException(404, 'Interactive image session not found or expired')
    session['active'] += 1
    try:
        result = await svc.run_gpu(svc.engine.predict_interactive, session['state'], **data.model_dump())
        result = await asyncio.get_running_loop().run_in_executor(svc.cpu_pool, encode_results, result)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        session['active'] -= 1
    if session_id in svc.interactive_sessions:
        svc.interactive_sessions.move_to_end(session_id)
    session['last_used'] = time.time()
    return result


@app.post('/v1/interactive/sessions/{session_id}/segment')
async def segment_cached_image(session_id: str, data: CachedSegmentInput):
    svc.expire_interactive_sessions()
    session = svc.interactive_sessions.get(session_id)
    if session is None:
        raise HTTPException(404, 'Interactive image session not found or expired')
    if data.box_labels is not None and data.boxes_xyxy is None:
        raise HTTPException(400, 'box_labels requires boxes_xyxy')
    session['active'] += 1
    started = time.perf_counter()
    try:
        result = await svc.run_gpu(svc.engine.infer_geometry, None, data.prompt,
            data.boxes_xyxy, data.box_labels if data.box_labels is not None else [True] * len(data.boxes_xyxy or []),
            data.threshold, data.max_detections, cached_state=session['state'])
        result['results'] = await asyncio.gather(*(
            asyncio.get_running_loop().run_in_executor(svc.cpu_pool, encode_results, row)
            for row in result['results']))
        result['server_total_ms'] = round((time.perf_counter()-started)*1000, 2)
        session['last_used'] = time.time()
        return result
    finally:
        session['active'] -= 1


@app.delete('/v1/interactive/sessions/{session_id}')
async def close_interactive_session(session_id: str):
    if svc.interactive_sessions.get(session_id, {}).get('active', 0):
        raise HTTPException(409, 'Cannot close an interactive session while it is processing')
    session = svc.interactive_sessions.pop(session_id, None)
    if session is None:
        return {'id': session_id, 'closed': True}
    del session
    return {'id': session_id, 'closed': True}


def _session_is_busy(session):
    if session.get('busy'):
        raise HTTPException(409, 'This video session is already processing a request')
    session['busy'] = True


async def _get_video_session(session_id):
    session = svc.video_sessions.get(session_id)
    if session is None:
        raise HTTPException(404, 'Video session not found or closed')
    if time.time() - session['last_used'] > MAX_VIDEO_SESSION_TTL:
        raise HTTPException(410, 'Video session expired; upload the video again')
    return session


async def _release_video_session(session, touch=True):
    async with svc.video_session_lock:
        if touch:
            session['last_used'] = time.time()
        session['busy'] = False


@app.post('/v1/videos')
async def create_video_session(file: Annotated[UploadFile, File()]):
    suffix = Path(file.filename or '').suffix.lower()
    if suffix not in {'.mp4', '.mov', '.avi', '.mkv'}:
        raise HTTPException(415, 'Upload an MP4, MOV, AVI, or MKV video')
    await svc.cleanup_video_sessions()
    async with svc.video_session_lock:
        if len(svc.video_sessions) + int(svc.video_reserved) >= MAX_VIDEO_SESSIONS:
            raise HTTPException(429, 'Video session capacity reached; close the active session first')
        svc.video_reserved = True
    session_id = uuid.uuid4().hex
    path = VIDEO_DIR / (session_id + suffix)
    size = 0
    try:
        async with svc.video_upload_semaphore:
            with open(path, 'xb') as destination:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_VIDEO_BYTES:
                        raise HTTPException(413, 'Video exceeds the 256 MiB upload limit')
                    destination.write(chunk)
            if size == 0:
                raise HTTPException(400, 'Uploaded video is empty')
        from .video_engine import inspect_video, load_video_frames
        metadata = await asyncio.get_running_loop().run_in_executor(
            svc.cpu_pool, inspect_video, path
        )
        frames = await asyncio.get_running_loop().run_in_executor(svc.cpu_pool, load_video_frames, path)
        engine = await svc.run_gpu(svc.get_video_engine)
        session = await svc.run_gpu(engine.start, path, metadata, frames)
        metadata = session['metadata']
        session.update({
            'id': session_id,
            'path': path,
            'last_used': time.time(),
            'busy': False,
        })
        async with svc.video_session_lock:
            svc.video_sessions[session_id] = session
            svc.video_reserved = False
        return {
            'id': session_id,
            'object': 'sam3.video_session',
            'model': MODEL_NAME,
            'status': 'ready',
            **metadata,
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        await file.close()
        async with svc.video_session_lock:
            svc.video_reserved = False
        if session_id not in svc.video_sessions:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)


@app.get('/v1/videos/{session_id}')
async def video_session_status(session_id: str):
    session = await _get_video_session(session_id)
    session['last_used'] = time.time()
    return {
        'id': session_id,
        'object': 'sam3.video_session',
        'status': 'processing' if session['busy'] else 'ready',
        **session['metadata'],
    }


@app.post('/v1/videos/{session_id}/prompts')
async def add_video_prompt(session_id: str, data: VideoPromptInput):
    async with svc.video_session_lock:
        session = await _get_video_session(session_id)
        _session_is_busy(session)
    try:
        frame_count = session['metadata']['frame_count']
        if data.frame_index >= frame_count:
            raise HTTPException(400, 'frame_index is outside the video')
        if data.points is not None:
            if data.point_labels is None or len(data.points) != len(data.point_labels):
                raise HTTPException(400, 'points and point_labels must have matching lengths')
            if data.text is not None or data.boxes_xywh is not None or data.obj_id is None:
                raise HTTPException(400, 'Point prompts require obj_id and cannot be combined with text or boxes')
            if not data.points or any(len(point) != 2 or not all(0 <= value <= 1 for value in point) for point in data.points):
                raise HTTPException(400, 'Video points must be normalized coordinates in [0,1]')
            if any(label not in (0, 1) for label in data.point_labels):
                raise HTTPException(400, 'point_labels must contain only 0 or 1')
        elif data.boxes_xywh is not None:
            if data.box_labels is None or len(data.boxes_xywh) != len(data.box_labels):
                raise HTTPException(400, 'boxes_xywh and box_labels must have matching lengths')
            if not data.boxes_xywh or any(len(box) != 4 or not all(np.isfinite(box)) or box[0] < 0 or box[1] < 0 or box[2] <= 0 or box[3] <= 0 or box[0] + box[2] > 1 or box[1] + box[3] > 1 for box in data.boxes_xywh):
                raise HTTPException(400, 'boxes_xywh must be normalized [x,y,width,height] boxes within [0,1]')
            if any(label not in (0, 1) for label in data.box_labels):
                raise HTTPException(400, 'box_labels must contain only 0 or 1')
        elif data.text is None:
            raise HTTPException(400, 'Provide text, boxes_xywh, or points')
        if data.points is None and data.point_labels is not None:
            raise HTTPException(400, 'point_labels requires points')
        if data.boxes_xywh is None and data.box_labels is not None:
            raise HTTPException(400, 'box_labels requires boxes_xywh')
        if data.points is None and data.obj_id is not None:
            raise HTTPException(400, 'obj_id is used with point prompts')
        result = await svc.run_gpu(
                svc.video_engine.add_prompt,
                session,
                frame_index=data.frame_index,
                text=data.text,
                boxes_xywh=data.boxes_xywh,
                box_labels=data.box_labels,
                points=data.points,
                point_labels=data.point_labels,
                obj_id=data.obj_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (AssertionError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        await _release_video_session(session)
    return result


def _next_or_sentinel(iterator, sentinel):
    return next(iterator, sentinel)


@app.post('/v1/videos/{session_id}/propagate')
async def propagate_video(session_id: str, data: VideoPropagationInput):
    async with svc.video_session_lock:
        session = await _get_video_session(session_id)
        _session_is_busy(session)
    if data.start_frame_index is not None and data.start_frame_index >= session['metadata']['frame_count']:
        await _release_video_session(session)
        raise HTTPException(400, 'start_frame_index is outside the video')
    if not session['has_prompt']:
        await _release_video_session(session)
        raise HTTPException(400, 'Add a prompt before video propagation')
    engine = svc.video_engine
    iterator = engine.propagate(
        session,
        direction=data.direction,
        start_frame_index=data.start_frame_index,
        max_frames=data.max_frames,
    )
    if not data.stream:
        try:
            frames = []
            while True:
                frame = await svc.run_gpu(_next_or_sentinel, iterator, None)
                if frame is None:
                    break
                frames.append(frame)
        finally:
            with anyio.CancelScope(shield=True):
                await asyncio.get_running_loop().run_in_executor(svc.gpu_pool, iterator.close)
                await _release_video_session(session)
        return {
            'id': session_id,
            'object': 'sam3.video_propagation',
            'frames': frames,
        }

    sentinel = object()
    async def events():
        try:
            while True:
                frame = await svc.run_gpu(_next_or_sentinel, iterator, sentinel)
                if frame is sentinel:
                    break
                yield 'data: ' + json.dumps(frame, separators=(',', ':')) + '\n\n'
            yield 'data: [DONE]\n\n'
        except Exception as exc:
            LOG.exception('Video propagation failed')
            yield 'event: error\ndata: ' + json.dumps({'detail': str(exc)}) + '\n\n'
        finally:
            # Shield cleanup from StreamingResponse's disconnect cancellation.
            with anyio.CancelScope(shield=True):
                await asyncio.get_running_loop().run_in_executor(svc.gpu_pool, iterator.close)
                await _release_video_session(session)
    return StreamingResponse(events(), media_type='text/event-stream', headers={
        'Cache-Control': 'no-cache',
        'X-Accel-Buffering': 'no',
    })


@app.post('/v1/videos/{session_id}/reset')
async def reset_video_session(session_id: str):
    async with svc.video_session_lock:
        session = await _get_video_session(session_id)
        _session_is_busy(session)
    try:
        await svc.run_gpu(svc.video_engine.reset, session)
    finally:
        await _release_video_session(session)
    return {'id': session_id, 'reset': True}


@app.delete('/v1/videos/{session_id}/objects/{object_id}')
async def remove_video_object(session_id: str, object_id: int):
    if object_id < 0:
        raise HTTPException(400, 'object_id must be non-negative')
    async with svc.video_session_lock:
        session = await _get_video_session(session_id)
        _session_is_busy(session)
    try:
        await svc.run_gpu(svc.video_engine.remove_object, session, object_id)
    except (AssertionError, RuntimeError) as exc:
        raise HTTPException(404, str(exc)) from exc
    finally:
        await _release_video_session(session)
    return {'id': session_id, 'object_id': object_id, 'removed': True}


@app.delete('/v1/videos/{session_id}')
async def close_video_session(session_id: str):
    async with svc.video_session_lock:
        session = svc.video_sessions.get(session_id)
        if session is None:
            return {'id': session_id, 'closed': True}
        if session['busy']:
            raise HTTPException(409, 'Cannot close a video session while it is processing')
        session['busy'] = True
    try:
        with anyio.CancelScope(shield=True):
            await asyncio.get_running_loop().run_in_executor(svc.gpu_pool, svc.video_engine.close, session)
    finally:
        async with svc.video_session_lock:
            svc.video_sessions.pop(session_id, None)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(session['path'])
    return {'id': session_id, 'closed': True}


@app.post('/v1/segment')
async def segment(data: InputImage):
    if data.boxes_xyxy is not None:
        return await svc.geometry(data.image_base64, data.prompt, data.boxes_xyxy,
                                   data.box_labels, data.threshold, data.max_detections)
    if data.box_labels is not None:
        raise HTTPException(400, 'box_labels requires boxes_xyxy')
    return await svc.submit([(data.image_base64, data.prompt, data.threshold, data.max_detections)])


@app.post('/v1/segment-batch')
async def segment_batch(data: BatchInput):
    if not any(image.boxes_xyxy is not None or image.box_labels is not None for image in data.images):
        return await svc.submit([(i.image_base64, i.prompt, i.threshold, i.max_detections) for i in data.images])
    started = time.perf_counter()
    rows = await asyncio.gather(*(segment(image) for image in data.images))
    return {'results': [row['results'][0] for row in rows],
            'server_total_ms': round((time.perf_counter()-started)*1000, 2)}


@app.post('/v1/segment-file')
async def segment_file(file: Annotated[UploadFile, File()], prompt: Annotated[str, Form(min_length=1, max_length=256)], threshold: Annotated[float, Form(ge=0, le=1)] = 0.5, max_detections: Annotated[int, Form(ge=1, le=200)] = 100):
    raw = await file.read(MAX_BYTES + 1)
    return await svc.submit([(raw, prompt, threshold, max_detections)])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--host')
    cli.add_argument('--port', type=int)
    cli.add_argument('--served-model-name')
    cli.add_argument('--model', help='Path to the SAM3 checkpoint')
    cli.add_argument('--api-key')
    cli.add_argument('--max-num-seqs', type=int)
    cli.add_argument('--max-batch-size', type=int, choices=[8, 16, 32, 48, 64])
    cli.add_argument('--max-gpu-memory-gb', type=float)
    cli.add_argument('--gpu-memory-utilization', type=float)
    args = cli.parse_args()
    fields = {
        'host': 'SAM3_HOST', 'port': 'SAM3_PORT',
        'served_model_name': 'SAM3_MODEL_NAME', 'model': 'SAM3_CHECKPOINT',
        'api_key': 'SAM3_API_KEY', 'max_num_seqs': 'SAM3_CAPACITY',
        'max_batch_size': 'SAM3_BATCH_SIZE',
        'max_gpu_memory_gb': 'SAM3_MAX_GPU_MEMORY_GB',
        'gpu_memory_utilization': 'SAM3_GPU_MEMORY_FRACTION',
    }
    if args.max_num_seqs is not None and not 64 <= args.max_num_seqs <= 1024:
        cli.error('--max-num-seqs must be between 64 and 1024')
    if args.max_gpu_memory_gb is not None and not 8 <= args.max_gpu_memory_gb <= 37:
        cli.error('--max-gpu-memory-gb must be between 8 and 37 (decimal GB)')
    if args.gpu_memory_utilization is not None and not 0 < args.gpu_memory_utilization <= 1:
        cli.error('--gpu-memory-utilization must be in (0,1] and is still clamped by the process budget')
    for name, env_name in fields.items():
        value = getattr(args, name)
        if value is not None:
            os.environ[env_name] = str(value)
    global API_KEY, BATCH_SIZE, CAPACITY, MODEL_NAME
    API_KEY = os.getenv('SAM3_API_KEY', '')
    BATCH_SIZE = int(os.getenv('SAM3_BATCH_SIZE', '32'))
    CAPACITY = int(os.getenv('SAM3_CAPACITY', '256'))
    MODEL_NAME = os.getenv('SAM3_MODEL_NAME', 'sam3')
    if os.getenv('SAM3_HOST', '127.0.0.1') not in {'127.0.0.1', 'localhost', '::1'} and not API_KEY:
        cli.error('Set SAM3_API_KEY before binding the service to a non-loopback address')
    svc.queue = asyncio.Queue(maxsize=CAPACITY)
    from . import optimized_engine

    optimized_engine.MAX_BATCH = BATCH_SIZE
    optimized_engine.LIMIT_BYTES = int(
        float(os.getenv('SAM3_MAX_GPU_MEMORY_GB', '37')) * 1e9
    )
    optimized_engine.BUCKETS = sorted(
        set(
            int(value)
            for value in os.getenv('SAM3_GRAPH_BUCKETS', '1,2,4,8,12,16,24,32').split(',')
            if int(value) <= BATCH_SIZE
        ) | {BATCH_SIZE}
    )
    import uvicorn

    uvicorn.run(
        'sam3.api.server:app',
        host=os.getenv('SAM3_HOST', '127.0.0.1'),
        port=int(os.getenv('SAM3_PORT', '8034')),
        workers=1,
        backlog=1024,
        timeout_keep_alive=30,
        access_log=False,
    )


if __name__ == '__main__':
    main()
