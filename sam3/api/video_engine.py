"""Bounded SAM3 video-session adapter for the HTTP service."""
import gc
import os
import time
from collections import OrderedDict
from collections.abc import MutableMapping
from types import MethodType

import numpy as np
import torch
from pycocotools import mask as coco_mask
from .config import get_checkpoint

MAX_VIDEO_FRAMES = int(os.getenv('SAM3_VIDEO_MAX_FRAMES', '300'))
MAX_VIDEO_PIXELS = 4096 * 4096
MAX_VIDEO_OBJECTS = int(os.getenv('SAM3_VIDEO_MAX_OBJECTS', '16'))


class PackedFrameMasks(MutableMapping):
    """Lossless CPU RLE cache with the mapping API expected by upstream."""
    def __init__(self, masks):
        self.encoded = {}
        for object_id, mask in masks.items():
            self[object_id] = mask

    def __getitem__(self, object_id):
        decoded = coco_mask.decode(self.encoded[object_id]).astype(np.bool_)
        return torch.from_numpy(decoded)[None].to('cuda')

    def __setitem__(self, object_id, mask):
        array = mask.squeeze(0).detach().cpu().numpy()
        self.encoded[object_id] = coco_mask.encode(np.asfortranarray(array, dtype=np.uint8))

    def __delitem__(self, object_id):
        del self.encoded[object_id]

    def __iter__(self):
        return iter(self.encoded)

    def __len__(self):
        return len(self.encoded)

    def __contains__(self, object_id):
        return object_id in self.encoded

    def copy(self):
        return {object_id: self[object_id] for object_id in self.encoded}


def cache_frame_on_cpu(self, inference_state, frame_idx, obj_id_to_mask, **kwargs):
    from sam3.model.sam3_video_inference import Sam3VideoInference
    Sam3VideoInference._cache_frame_outputs(self, inference_state, frame_idx, obj_id_to_mask, **kwargs)
    cached = inference_state['cached_frame_outputs'][frame_idx]
    inference_state['cached_frame_outputs'][frame_idx] = PackedFrameMasks(cached)


def init_tracker_with_bounded_history(self, inference_state):
    return self.tracker.init_state(
        cached_features=inference_state['feature_cache'],
        video_height=inference_state['orig_height'], video_width=inference_state['orig_width'],
        num_frames=inference_state['num_frames'],
        offload_state_to_cpu=inference_state.get('cpu_state_offload', False))


class CPUVideoFrames:
    """Indexable CPU frames; never copied as one large tensor to CUDA."""
    def __init__(self, frames, height, width):
        self.frames, self.height, self.width = frames, height, width
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        index = int(index)
        if index not in self.cache:
            image = torch.from_numpy(self.frames[index]).permute(2, 0, 1).float()
            image.div_(255).sub_(0.5).div_(0.5)
            self.cache[index] = image.to(torch.float16).contiguous()
        self.cache.move_to_end(index)
        while len(self.cache) > 2:
            self.cache.popitem(last=False)
        return self.cache[index]


def load_video_frames(path, image_size=1008):
    import cv2

    capture = cv2.VideoCapture(path)
    frames = []
    height = width = None
    try:
        if not capture.isOpened():
            raise ValueError('Unable to decode video')
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if len(frames) >= MAX_VIDEO_FRAMES:
                raise ValueError(f'Video exceeds {MAX_VIDEO_FRAMES} decoded frames')
            h, w = frame.shape[:2]
            if h * w > MAX_VIDEO_PIXELS or (height is not None and (h, w) != (height, width)):
                raise ValueError('Video frames must have a fixed size of at most 16 megapixels')
            height, width = h, w
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_CUBIC))
    finally:
        capture.release()
    if not frames:
        raise ValueError('Video has no readable frames')
    return CPUVideoFrames(frames, height, width)


def inspect_video(path):
    import cv2

    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            raise ValueError('Unable to decode video; upload a supported MP4, MOV, or AVI file')
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        if frames < 1 or width < 1 or height < 1:
            raise ValueError('Video has no readable frames')
        if frames > MAX_VIDEO_FRAMES:
            raise ValueError(f'Video exceeds {MAX_VIDEO_FRAMES} frames')
        if width * height > MAX_VIDEO_PIXELS:
            raise ValueError('Video frame exceeds 16 megapixels')
        return {
            'frame_count': frames,
            'width': width,
            'height': height,
            'fps': round(fps, 3),
            'duration_seconds': round(frames / fps, 3) if fps > 0 else None,
        }
    finally:
        capture.release()


class VideoEngine:
    def __init__(self, image_engine=None):
        from sam3.model_builder import build_sam3_video_model

        self.model = build_sam3_video_model(
            checkpoint_path=str(get_checkpoint()),
            load_from_HF=False,
            compile=False,
        ).eval()
        self.model.max_num_objects = MAX_VIDEO_OBJECTS
        self.model._cache_frame_outputs = MethodType(cache_frame_on_cpu, self.model)
        self.model._init_new_tracker_state = MethodType(init_tracker_with_bounded_history, self.model)
        self.shared_parameter_bytes = 0
        if image_engine is not None:
            parameters = dict(image_engine.model.named_parameters())
            for module_name, module in self.model.named_modules():
                source_name = (module_name.removeprefix('detector.') if module_name.startswith('detector.')
                               else 'inst_interactive_predictor.model.' + module_name.removeprefix('tracker.')
                               if module_name.startswith('tracker.') else None)
                if source_name is None:
                    continue
                for name, parameter in list(module._parameters.items()):
                    shared = parameters.get(source_name + '.' + name)
                    if parameter is not None and shared is not None and parameter.shape == shared.shape:
                        module.register_parameter(name, shared)
                        self.shared_parameter_bytes += shared.numel() * shared.element_size()
            # Both branches use exactly the same checkpoint and image encoder.
            # Reuse its compiled trunk while retaining separate video state and
            # tracker configuration (including temporal disambiguation).
            self.model.detector.backbone.vision_backbone.trunk = image_engine.model.backbone.vision_backbone.trunk
            gc.collect()
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def start(self, path, metadata=None, frames=None):
        metadata = metadata or inspect_video(path)
        frames = frames or load_video_frames(path, self.model.image_size)
        # The upstream cv2 path omits /255 and returns a Tensor that its state
        # constructor moves wholesale to CUDA despite offload_video_to_cpu.
        # Inject a normalized CPU sequence only during state construction. All
        # model operations are serialized by the service's GPU owner thread.
        from sam3.model import sam3_video_inference
        original_loader = sam3_video_inference.load_resource_as_video_frames
        try:
            sam3_video_inference.load_resource_as_video_frames = lambda **kwargs: (frames, frames.height, frames.width)
            state = self.model.init_state(resource_path=path, offload_video_to_cpu=True)
        finally:
            sam3_video_inference.load_resource_as_video_frames = original_loader
        metadata = dict(metadata, frame_count=len(frames))
        state['cpu_state_offload'] = len(frames) > 120 or frames.width * frames.height > 1920 * 1080
        metadata['duration_seconds'] = round(len(frames) / metadata['fps'], 3) if metadata['fps'] > 0 else None
        return {'state': state, 'metadata': metadata, 'created_at': time.time(), 'has_prompt': False}

    @torch.inference_mode()
    def add_prompt(self, session, frame_index, text=None, boxes_xywh=None,
                   box_labels=None, points=None, point_labels=None, obj_id=None):
        object_ids = session['state']['tracker_metadata'].get('obj_ids_all_gpu', [])
        if points is not None and obj_id not in object_ids and len(object_ids) >= MAX_VIDEO_OBJECTS:
            raise ValueError(f'Video session is limited to {MAX_VIDEO_OBJECTS} tracked objects')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if points is not None and frame_index not in session['state']['cached_frame_outputs']:
                # Upstream point refinement assumes this frame already has a
                # detector cache, including when points create the first object.
                self.model._run_single_frame_inference(session['state'], frame_index, reverse=False)
            frame_index, output = self.model.add_prompt(
                inference_state=session['state'], frame_idx=frame_index,
                text_str=text, boxes_xywh=boxes_xywh, box_labels=box_labels,
                points=points, point_labels=point_labels, obj_id=obj_id,
                rel_coordinates=True)
        session['has_prompt'] = True
        return self.format_frame(frame_index, output)

    @staticmethod
    def format_frame(frame_index, output):
        objects = []
        for object_id, score, box, mask in zip(
            output['out_obj_ids'],
            output['out_probs'],
            output['out_boxes_xywh'],
            output['out_binary_masks'],
        ):
            rle = coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8))
            rle['counts'] = rle['counts'].decode('ascii')
            objects.append({
                'id': int(object_id),
                'score': float(score),
                'box_xywh_normalized': [float(x) for x in box],
                'mask_rle': rle,
            })
        return {'frame_index': int(frame_index), 'objects': objects}

    @torch.inference_mode()
    def propagate(self, session, direction, start_frame_index, max_frames):
        count = session['metadata']['frame_count']
        if not session['has_prompt']:
            raise ValueError('Add a text, box, or point prompt before propagation')
        start = start_frame_index
        limit = min(max_frames, MAX_VIDEO_FRAMES, count)
        if start is None:
            start = min(index for index, output in enumerate(session['state']['previous_stages_out'])
                        if output is not None)
        remaining = limit
        for reverse in ([False, True] if direction == 'both' else [direction == 'backward']):
            if remaining <= 0:
                break
            tracking_limit = remaining if reverse else remaining - 1
            processing_order, _ = self.model._get_processing_order(
                session['state'], start, tracking_limit, reverse)
            if any(index not in session['state']['cached_frame_outputs'] for index in processing_order):
                # Upstream assumes a propagation covers the whole video. Its
                # action history otherwise switches later bounded requests to
                # fetching masks for frames that have never been processed.
                from sam3.model.sam3_video_inference import Sam3VideoInference
                propagate = lambda **kwargs: Sam3VideoInference.propagate_in_video(self.model, **kwargs)
                self.model.add_action_history(session['state'], 'propagation_full', frame_idx=start)
            else:
                propagate = self.model.propagate_in_video
            iterator = propagate(
                inference_state=session['state'], start_frame_idx=start,
                max_frame_num_to_track=tracking_limit, reverse=reverse)
            try:
                while remaining:
                    # Autocast must end before each yield: image requests use
                    # the same GPU thread between successive video frames.
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        item = next(iterator, None)
                    if item is None:
                        break
                    frame_index, output = item
                    remaining -= 1
                    yield self.format_frame(frame_index, output)
            finally:
                iterator.close()

    @torch.inference_mode()
    def remove_object(self, session, object_id):
        self.model.remove_object(
            inference_state=session['state'],
            obj_id=object_id,
            is_user_action=True,
        )

    @torch.inference_mode()
    def reset(self, session):
        self.model.reset_state(session['state'])
        session['has_prompt'] = False

    def close(self, session):
        session['state'].clear()
        del session
        gc.collect()
        torch.cuda.empty_cache()
