"""Bounded single-GPU SAM3 engine with captured inference graphs."""
import logging
import os
import threading
import time
from collections import OrderedDict
from types import MethodType, SimpleNamespace

import pynvml
import torch
from PIL import Image
import numpy as np
from torchvision.transforms import v2
from sam3.model_builder import build_sam3_image_model
from sam3.model.box_ops import box_cxcywh_to_xyxy
from sam3.model.data_misc import FindStage
from sam3.model.sam3_image_processor import Sam3Processor
from .config import get_checkpoint

LOG = logging.getLogger('sam3-engine')
MAX_BATCH = int(os.getenv('SAM3_BATCH_SIZE', '32'))
BUCKETS = sorted(set([int(x) for x in os.getenv('SAM3_GRAPH_BUCKETS', '1,2,4,8,12,16,24,32').split(',') if int(x) <= MAX_BATCH] + [MAX_BATCH]))
LIMIT_BYTES = int(float(os.getenv('SAM3_MAX_GPU_MEMORY_GB', '37')) * 1e9)
if not 8e9 <= LIMIT_BYTES <= 37e9:
    raise ValueError('SAM3_MAX_GPU_MEMORY_GB must be between 8 and 37 decimal GB')


class MemoryMonitor:
    def __init__(self):
        self.corex = "Iluvatar" in torch.cuda.get_device_name(0)
        self.corex_provider = None
        if self.corex:
            from .corex_memory import CorexProcessMemory
            self.corex_provider = CorexProcessMemory()
        else:
            pynvml.nvmlInit()
            visible_device = str(getattr(torch.cuda.get_device_properties(0), 'uuid', ''))
            if not visible_device.startswith(('GPU-', 'MIG-')):
                visible_device = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',', 1)[0].strip()
            if visible_device.startswith(('GPU-', 'MIG-')):
                self.handle = pynvml.nvmlDeviceGetHandleByUUID(visible_device)
            elif visible_device.isdecimal():
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(int(visible_device))
            else:
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.pid = os.getpid()
        self.current = 0
        self.peak = 0
        self.stopped = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True, name='gpu-memory-monitor')
        self.thread.start()

    def sample(self):
        processes = (self.corex_provider.processes() if self.corex_provider is not None
                     else pynvml.nvmlDeviceGetComputeRunningProcesses(self.handle))
        self.current = next((p.usedGpuMemory for p in processes if p.pid == self.pid), 0)
        self.peak = max(self.peak, self.current)
        return self.current

    def run(self):
        while not self.stopped.wait(0.1):
            try:
                self.sample()
                if self.current >= LIMIT_BYTES - 256 * 2**20:
                    # Allocator cap leaves 2.46 GiB headroom. Stop before the requested
                    # process-total ceiling if a future CUDA library uses that headroom.
                    LOG.critical('GPU memory safety stop: %.3f GB (ceiling %.3f GB)', self.current/1e9, LIMIT_BYTES/1e9)
                    os._exit(70)
            except Exception as exc:
                self.error = str(exc)
                LOG.exception('NVML memory sample failed')


def text_only_empty_boxes(geometry_encoder):
    original = geometry_encoder._encode_boxes
    def encode_boxes(self, boxes, boxes_mask, boxes_labels, img_feats):
        # For an empty box sequence, every original operation produces an empty
        # [0,B,d_model] embedding. Skip its CPU pinned-memory/ROI preparation.
        if boxes.shape[0] == 0:
            return torch.empty((0, boxes.shape[1], self.d_model), device=boxes.device, dtype=self.label_embed.weight.dtype), boxes_mask
        return original(boxes, boxes_mask, boxes_labels, img_feats)
    geometry_encoder._encode_boxes = MethodType(encode_boxes, geometry_encoder)


def prepare_inference_weights(model):
    # Autocast already uses BF16 for these weights. Store the same rounded
    # values once, instead of capturing and replaying their FP32 casts. Keep
    # normalization, embeddings, positions and other sensitive tensors in FP32.
    if os.getenv('SAM3_STATIC_BF16_WEIGHTS', '0') == '1':
        for module in model.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                for parameter in module.parameters(recurse=False):
                    parameter.data = parameter.data.to(torch.bfloat16)


def real_rotary(self, query, key):
    def rotate(tensor):
        pairs = tensor.float().reshape(*tensor.shape[:-1], -1, 2)
        real = pairs[..., 0] * self.rope_cos - pairs[..., 1] * self.rope_sin
        imag = pairs[..., 0] * self.rope_sin + pairs[..., 1] * self.rope_cos
        return torch.stack((real, imag), dim=-1).flatten(-2).to(tensor.dtype)
    return rotate(query), rotate(key)


def optimize_rotary(model):
    if os.getenv('SAM3_REAL_ROPE', '1') == '1':
        for block in model.backbone.vision_backbone.trunk.blocks:
            attention = block.attn
            if attention.use_rope:
                # Equivalent real arithmetic allows Inductor to fuse RoPE;
                # PyTorch 2.5 cannot generate fused complex-number operators.
                attention.register_buffer('rope_cos', attention.freqs_cis.real.contiguous())
                attention.register_buffer('rope_sin', attention.freqs_cis.imag.contiguous())
                attention._apply_rope = MethodType(real_rotary, attention)


def _compile_inference(function, **kwargs):
    backend = os.getenv('SAM3_COMPILE_BACKEND', 'inductor')
    kwargs['backend'] = backend
    if backend != 'inductor':
        kwargs.pop('mode', None)
    return torch.compile(function, **kwargs)


class Engine:
    def __init__(self):
        torch.set_num_threads(4)
        torch.set_num_interop_threads(2)
        corex = "Iluvatar" in torch.cuda.get_device_name(0)
        torch.backends.cuda.matmul.allow_tf32 = not corex
        torch.backends.cudnn.allow_tf32 = not corex
        torch.backends.cudnn.benchmark = True
        self.monitor = MemoryMonitor()
        total = torch.cuda.get_device_properties(0).total_memory
        # Decimal 37GB includes CUDA context/workspaces, whereas the PyTorch cap
        # only controls its caching allocator. Keep an explicit conservative gap.
        allocator_budget = min(32 * 2**30, LIMIT_BYTES - 2 * 2**30)
        utilization = float(os.getenv('SAM3_GPU_MEMORY_FRACTION', '0.40'))
        self.allocator_cap = int(min(allocator_budget, total * utilization))
        torch.cuda.set_per_process_memory_fraction(self.allocator_cap/total)
        compile_mode = os.getenv('SAM3_COMPILE_MODE', 'default')
        self.compile_backend = os.getenv('SAM3_COMPILE_BACKEND', 'inductor')
        self.model = build_sam3_image_model(
            checkpoint_path=str(get_checkpoint()),
            load_from_HF=False,
            enable_inst_interactivity=True,
            compile=False,
        )
        # Limit storage conversion to the ViT: PyTorch 2.5's detector padding
        # autotuner cannot benchmark mixed FP32/BF16 parameter storage safely.
        prepare_inference_weights(self.model.backbone.vision_backbone.trunk)
        optimize_rotary(self.model)
        # Compile the visual trunk independently: forward_grounding consumes
        # its features and does not include the image encoder in its graph.
        # Reusing the compiled trunk also accelerates image/video sessions.
        self.compiled_backbone = os.getenv('SAM3_COMPILE_BACKBONE', '1') == '1'
        if self.compiled_backbone:
            trunk = self.model.backbone.vision_backbone.trunk
            trunk.forward = _compile_inference(trunk.forward, fullgraph=True, mode=compile_mode)
        text_only_empty_boxes(self.model.geometry_encoder)
        self.eager_grounding = self.model.forward_grounding
        self.model.forward_grounding = _compile_inference(
            self.model.forward_grounding, fullgraph=True, mode=compile_mode
        )
        self.image_processor = Sam3Processor(self.model)
        self.interactive_predictor = self.model.inst_interactive_predictor
        grid_height, grid_width = self.interactive_predictor.model.sam_prompt_encoder.image_embedding_size
        self.interactive_predictor._bb_feat_sizes = [(grid_height * scale, grid_width * scale)
                                                      for scale in (4, 2, 1)]
        self.text_cache = OrderedDict()
        self.batches = self.images = 0
        self.last_ms = 0
        self.memory = {}
        self.graphs = {}
        self.shared_outputs = None
        self.pool = torch.cuda.graph_pool_handle()
        self.host_inputs = torch.empty((MAX_BATCH, 3, 1008, 1008), dtype=torch.uint8, pin_memory=True)
        # CUDA division by 255 rounds some byte values differently from the
        # original CPU preprocessing. A 256-entry table preserves those exact
        # FP32 values while retaining the smaller uint8 host/device transfer.
        self.pixel_values = torch.arange(256, dtype=torch.float32).div_(255).sub_(0.5).div_(0.5).cuda()
        # Fuse conversion and table lookup so a batch of bytes does not need
        # a temporary int64 image tensor before normalization.
        self.normalize_pixels = _compile_inference(
            lambda inputs: self.pixel_values[inputs.long()], fullgraph=True, mode='default')

    def texts(self, prompts):
        missing = list(dict.fromkeys(p for p in prompts if p not in self.text_cache))
        if missing:
            outputs = self.model.backbone.forward_text(missing, device='cuda')
            for i, prompt in enumerate(missing):
                self.text_cache[prompt] = {k: (v[i:i+1].clone() if k == 'language_mask' else v[:, i:i+1].clone()) for k, v in outputs.items()}
        values = [self.text_cache[p] for p in prompts]
        for p in prompts:
            self.text_cache.move_to_end(p)
        while len(self.text_cache) > 256:
            self.text_cache.popitem(last=False)
        if len(set(prompts)) == 1:
            return {k: v.expand(len(prompts), -1) if k == 'language_mask'
                    else v.expand(-1, len(prompts), -1) for k, v in values[0].items()}
        return {k: torch.cat([v[k] for v in values], dim=0 if k == 'language_mask' else 1) for k in values[0]}

    def detector_image_features(self, inputs):
        # The detector consumes only the SAM3 neck. The interactive SAM2 neck
        # is still available through Sam3Processor, but is unnecessary here.
        backbone = self.model.backbone
        neck = backbone.vision_backbone
        x = neck.trunk(inputs)[-1]
        count = len(neck.convs) - backbone.scalp
        features = [conv(x) for conv in neck.convs[:count]]
        positions = [neck.position_encoding(feat).to(feat.dtype) for feat in features]
        return {'vision_features': features[-1], 'vision_pos_enc': positions,
                'backbone_fpn': features, 'sam2_backbone_out': None}

    def core(self, inputs, text, stage, geometry):
        normalized = self.normalize_pixels(inputs)
        backbone = self.detector_image_features(normalized)
        backbone.update(text)
        out = self.model.forward_grounding(backbone_out=backbone, find_input=stage, geometric_prompt=geometry, find_target=None)
        return out['pred_logits'], out['presence_logit_dec'], out['pred_boxes'], out['pred_masks']

    @torch.inference_mode()
    def capture(self, n, tensor):
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            inputs = torch.stack([tensor] * n).cuda()
            # Captured text buffers must own storage: an expanded cache view
            # aliases other requests and cannot accept mixed-prompt copies.
            text = {key: value.clone() for key, value in self.texts(['truck'] * n).items()}
            indices = torch.arange(n, device='cuda')
            stage = FindStage(img_ids=indices, text_ids=indices, input_boxes=None, input_boxes_mask=None, input_boxes_label=None, input_points=None, input_points_mask=None)
            geometry = self.model._get_dummy_prompt(n)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    outputs = self.core(inputs, text, stage, geometry)
            torch.cuda.current_stream().wait_stream(stream)
            if self.shared_outputs is None:
                self.shared_outputs = tuple(torch.empty((MAX_BATCH, *value.shape[1:]),
                                                        dtype=value.dtype, device='cuda') for value in outputs)
            del outputs
            graph = torch.cuda.CUDAGraph()
            # The graph records weight casts too. No transient autocast weight
            # cache outside the graph is referenced after this context exits.
            with torch.cuda.graph(graph, pool=self.pool):
                produced = self.core(inputs, text, stage, geometry)
                for shared, value in zip(self.shared_outputs, produced):
                    shared[:n].copy_(value)
                outputs = tuple(shared[:n] for shared in self.shared_outputs)
            del produced
            # Index/prompt tensors are allocated outside the capture pool. Keep
            # them alive for as long as replay kernels reference their pointers.
            self.graphs[n] = (graph, inputs, text, outputs, stage, geometry)
            graph.replay()
            torch.cuda.synchronize()
            self.update_memory()
            LOG.warning('Captured batch=%d process=%.2f GB reserved=%.2f GiB', n, self.monitor.sample()/1e9, torch.cuda.memory_reserved()/2**30)

    def update_memory(self):
        self.monitor.sample()
        self.memory = {'allocated_mib': round(torch.cuda.memory_allocated()/2**20, 1), 'reserved_mib': round(torch.cuda.memory_reserved()/2**20, 1), 'peak_allocated_mib': round(torch.cuda.max_memory_allocated()/2**20, 1), 'process_bytes': self.monitor.current, 'peak_process_bytes': self.monitor.peak, 'process_limit_bytes': LIMIT_BYTES, 'allocator_limit_bytes': self.allocator_cap, 'monitor_interval_ms': 100, 'monitor_error': self.monitor.error}

    @torch.inference_mode()
    def infer(self, jobs):
        n = len(jobs)
        bucket = next(b for b in BUCKETS if b >= n)
        graph, inputs, text, outputs = self.graphs[bucket][:4]
        started = time.perf_counter()
        queue_ms = [(started-j.queued)*1000 for j in jobs]
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            torch.stack([j.tensor for j in jobs], out=self.host_inputs[:n])
            inputs[:n].copy_(self.host_inputs[:n], non_blocking=True)
            # Repeated padding rows are ignored in outputs, and avoid any NaNs in
            # padded attention rows. Requests never share mutable prompt state.
            if n < bucket:
                inputs[n:].copy_(inputs[:1].expand(bucket-n,-1,-1,-1))
            new_text = self.texts([j.prompt for j in jobs] + [jobs[-1].prompt]*(bucket-n))
            for key in text:
                text[key].copy_(new_text[key])
            graph.replay()
            logits, presence, boxes_all, masks_all = outputs
            results = self.postprocess(outputs, jobs)
            for i, result in enumerate(results):
                result.update(batch_size=n, graph_batch_size=bucket, queue_ms=round(queue_ms[i], 2))
            torch.cuda.synchronize()
        self.last_ms = (time.perf_counter()-started)*1000
        self.images += n
        self.batches += 1
        self.update_memory()
        for result in results:
            result['batch_inference_ms'] = round(self.last_ms,2)
        return results

    def postprocess(self, outputs, jobs):
        logits, presence, boxes_all, masks_all = outputs
        # One small score transfer replaces per-image nonzero/argsort GPU
        # synchronizations. Resize masks together by output size, with a fixed
        # workspace bound even for many detections or large input images.
        probabilities = (logits.sigmoid() * presence.sigmoid().unsqueeze(1)).squeeze(-1).float().cpu().numpy()
        results, groups = [], {}
        for i, job in enumerate(jobs):
            selected = np.flatnonzero(probabilities[i] > job.threshold)
            selected = selected[np.argsort(-probabilities[i, selected], kind='stable')[:job.max_detections]]
            width, height = job.size
            result = {'width': width, 'height': height, 'prompt': job.prompt,
                      '_scores': probabilities[i, selected], '_boxes': [None] * len(selected),
                      '_masks': [None] * len(selected)}
            results.append(result)
            for slot, query in enumerate(selected):
                groups.setdefault(job.size, []).append((i, int(query), slot))
        for (width, height), entries in groups.items():
            chunk_size = max(1, min(32, 64 * 1024 * 1024 // max(1, width * height * 4)))
            for offset in range(0, len(entries), chunk_size):
                chunk = entries[offset:offset + chunk_size]
                image_ids = torch.tensor([row[0] for row in chunk], device='cuda')
                query_ids = torch.tensor([row[1] for row in chunk], device='cuda')
                boxes = box_cxcywh_to_xyxy(boxes_all[image_ids, query_ids]).float()
                boxes *= torch.tensor([width, height, width, height], device='cuda')
                resized = torch.nn.functional.interpolate(
                    masks_all[image_ids, query_ids, None].float(), (height, width),
                    mode='bilinear', align_corners=False)
                masks = (resized[:, 0] > 0).cpu().numpy()
                boxes = boxes.cpu().numpy()
                for j, (image_id, _, slot) in enumerate(chunk):
                    results[image_id]['_masks'][slot] = masks[j]
                    results[image_id]['_boxes'][slot] = boxes[j]
        return results

    def _normalize_mask_input(self, mask_input):
        if mask_input is None:
            return None
        mask = np.asarray(mask_input, dtype=np.float32)
        if mask.ndim == 2:
            mask = mask[None, ...]
        expected = self.interactive_predictor.model.sam_prompt_encoder.mask_input_size
        if mask.shape != (1, *expected):
            raise ValueError(f'mask_input must be one low-resolution logit mask with shape [1,{expected[0]},{expected[1]}]')
        if not np.isfinite(mask).all():
            raise ValueError('mask_input must contain only finite values')
        return mask

    @torch.inference_mode()
    def create_interactive_image_state(self, image):
        image = image.convert('RGB')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tensor = v2.functional.resize(v2.functional.to_image(image), [1008, 1008]).contiguous()
            inputs = tensor[None].to('cuda').float().div_(255).sub_(0.5).div_(0.5)
            base_state = {'backbone_out': self.model.backbone.forward_image(inputs)}
            backbone_out = base_state['backbone_out']['sam2_backbone_out']
            predictor = self.interactive_predictor
            decoder = predictor.model.sam_mask_decoder
            backbone_out['backbone_fpn'][0] = decoder.conv_s0(backbone_out['backbone_fpn'][0])
            backbone_out['backbone_fpn'][1] = decoder.conv_s1(backbone_out['backbone_fpn'][1])
            _, vision_feats, _, _ = predictor.model._prepare_backbone_features(backbone_out)
            vision_feats[-1] = vision_feats[-1] + predictor.model.no_mem_embed
            features = [
                feat.permute(1, 2, 0).view(1, -1, *feat_size)
                for feat, feat_size in zip(vision_feats[::-1], predictor._bb_feat_sizes[::-1])
            ][::-1]
        state = {
            'features': {'image_embed': features[-1], 'high_res_feats': features[:-1]},
            'detector_features': {**base_state['backbone_out'], 'sam2_backbone_out': None},
            'original_hw': [(image.height, image.width)],
            'width': image.width,
            'height': image.height,
        }
        return state

    @torch.inference_mode()
    def predict_interactive(self, state, point_coords=None, point_labels=None,
                            box_xyxy=None, mask_input=None, multimask_output=True,
                            return_mask_logits=False):
        predictor = self.interactive_predictor
        if (point_coords is None) != (point_labels is None):
            raise ValueError('point_coords and point_labels must be provided together')
        points = None if point_coords is None else np.asarray(point_coords, dtype=np.float32)
        labels = None if point_labels is None else np.asarray(point_labels, dtype=np.int32)
        if points is not None and (points.ndim != 2 or points.shape[1] != 2 or not 1 <= len(points) <= 32):
            raise ValueError('point_coords must have shape [1-32,2]')
        if points is not None and (not np.isfinite(points).all() or
                                  (points < 0).any() or (points[:, 0] >= state['width']).any() or
                                  (points[:, 1] >= state['height']).any()):
            raise ValueError('point_coords must be finite pixel coordinates inside the image')
        if labels is not None and (labels.ndim != 1 or labels.shape[0] != points.shape[0] or not np.isin(labels, [0, 1]).all()):
            raise ValueError('point_labels must match point_coords and contain only 0 or 1')
        box = None if box_xyxy is None else np.asarray(box_xyxy, dtype=np.float32)
        if box is not None and (box.shape != (4,) or not np.isfinite(box).all()):
            raise ValueError('box_xyxy must contain four finite pixel coordinates')
        if points is None and box is None and mask_input is None:
            raise ValueError('Provide point_coords, box_xyxy, or mask_input')
        if box is not None:
            x0, y0, x1, y1 = box.tolist()
            if not (0 <= x0 < x1 <= state['width'] and 0 <= y0 < y1 <= state['height']):
                raise ValueError('box_xyxy must be an in-bounds pixel box with positive area')
        mask = self._normalize_mask_input(mask_input)
        predictor._features = state['features']
        predictor._orig_hw = state['original_hw']
        predictor._is_image_set = True
        try:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                masks, scores, low_res = predictor.predict(
                    point_coords=points,
                    point_labels=labels,
                    box=box,
                    mask_input=mask,
                    multimask_output=multimask_output,
                    return_logits=True,
                    normalize_coords=True,
                )
        finally:
            predictor.reset_predictor()
        masks = masks > predictor.mask_threshold
        return {
            'width': state['width'],
            'height': state['height'],
            '_scores': scores.astype(np.float32),
            '_boxes': [None] * len(scores),
            '_masks': [mask.astype(np.uint8) for mask in masks],
            'mask_logits': low_res.tolist() if return_mask_logits else None,
            'mask_logits_size': list(low_res.shape[-2:]),
        }

    @torch.inference_mode()
    def infer_interactive(self, image, **options):
        state = self.create_interactive_image_state(image)
        return self.predict_interactive(state, **options)

    @torch.inference_mode()
    def infer_geometry(self, image, prompt, boxes_xyxy, box_labels,
                       threshold=0.5, max_detections=100, cached_state=None):
        if boxes_xyxy is None:
            boxes_xyxy, box_labels = [], []
        if len(boxes_xyxy) != len(box_labels) or len(boxes_xyxy) > 32:
            raise ValueError('Provide 1-32 boxes and a matching box_labels list')
        if not boxes_xyxy and not prompt:
            raise ValueError('Provide a text prompt or at least one box')
        if cached_state is None:
            image = image.convert('RGB')
            width, height = image.size
        else:
            width, height = cached_state['width'], cached_state['height']
        normalized_boxes = []
        for box in boxes_xyxy:
            if len(box) != 4 or not np.isfinite(box).all():
                raise ValueError('Each box_xyxy must contain four finite pixel coordinates')
            x0, y0, x1, y1 = [float(x) for x in box]
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError('Each box_xyxy must be an in-bounds pixel box with positive area')
            normalized_boxes.append([(x0+x1)/(2*width), (y0+y1)/(2*height),
                                     (x1-x0)/width, (y1-y0)/height])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if cached_state is None:
                tensor = v2.functional.resize(v2.functional.to_image(image), [1008, 1008]).contiguous()
                inputs = tensor[None].to('cuda').float().div_(255).sub_(0.5).div_(0.5)
                backbone = self.detector_image_features(inputs)
            else:
                backbone = dict(cached_state['detector_features'])
            text = prompt or 'visual'
            backbone.update(self.texts([text]))
            geometry = self.model._get_dummy_prompt()
            if normalized_boxes:
                geometry.append_boxes(
                    torch.tensor(normalized_boxes, device='cuda', dtype=torch.float32)[:, None],
                    torch.tensor(box_labels, device='cuda', dtype=torch.bool)[:, None])
            forward = self.model.forward_grounding if cached_state is not None and not normalized_boxes else self.eager_grounding
            output = forward(backbone_out=backbone, find_input=self.image_processor.find_stage,
                             geometric_prompt=geometry, find_target=None)
            job = SimpleNamespace(size=(width, height), prompt=text, threshold=threshold, max_detections=max_detections)
            results = self.postprocess((output['pred_logits'], output['presence_logit_dec'],
                                        output['pred_boxes'], output['pred_masks']), [job])
        self.update_memory()
        return {'results': results}

    def warmup(self):
        image = Image.new('RGB', (1024, 768))
        tensor = v2.functional.resize(v2.functional.to_image(image), [1008, 1008])
        for n in BUCKETS:
            self.capture(n,tensor)
        torch.cuda.empty_cache()
        for n in BUCKETS:
            jobs = [SimpleNamespace(tensor=tensor,size=image.size,prompt='truck',threshold=0.5,max_detections=100,queued=time.perf_counter()) for _ in range(n)]
            self.infer(jobs)
        # Warm cached-image grounding as well, so the first interactive client
        # never pays for another detector compilation after readiness.
        state = self.create_interactive_image_state(image)
        self.infer_geometry(None, 'truck', None, None, cached_state=state)
        self.predict_interactive(state, point_coords=[[500, 400]], point_labels=[1], multimask_output=False)
        del state
        torch.cuda.empty_cache()
        self.images = self.batches = 0
        self.update_memory()

    def close(self):
        self.monitor.stopped.set()
