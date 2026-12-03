"""Native HTTP adapter around the official SAM3.1 Multiplex predictor."""
import gc
import os
from pathlib import Path
import time
from types import MethodType

import numpy as np
import torch

from .video_engine import (MAX_VIDEO_OBJECTS, MAX_VIDEO_FRAMES, VideoEngine,
                           inspect_video, load_video_frames, init_tracker_with_bounded_history)


class MultiplexVideoEngine:
    def __init__(self, image_engine=None):
        from sam3.model_builder import build_sam3_predictor
        from .corex_attention import install_corex_attention

        path = Path(os.environ['SAM3_VIDEO_CHECKPOINT']).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f'SAM3.1 checkpoint is missing: {path}')
        self.checkpoint = str(path)
        self.predictor = build_sam3_predictor(
            checkpoint_path=self.checkpoint, version='sam3.1',
            max_num_objects=MAX_VIDEO_OBJECTS, multiplex_count=16,
            use_fa3=False, use_rope_real=True, compile=False, warm_up=False,
            async_loading_frames=False,
            session_expiration_sec=int(os.getenv('SAM3_VIDEO_SESSION_TTL', '1800')),
        )
        # The official constructor enters a lifetime autocast context. The HTTP
        # GPU owner also serves image requests, so use an explicit per-call scope.
        self.predictor.bf16_context.__exit__(None, None, None)
        self.predictor.bf16_context = None
        if 'Iluvatar' in torch.cuda.get_device_name(0):
            install_corex_attention()
            torch.backends.cudnn.allow_tf32 = False
        self.model = self.predictor.model
        default_batch = '4' if 'Iluvatar' in torch.cuda.get_device_name(0) else '16'
        self.grounding_batch_size = int(os.getenv('SAM3_VIDEO_GROUNDING_BATCH_SIZE', default_batch))
        if not 1 <= self.grounding_batch_size <= 16:
            raise ValueError('SAM3_VIDEO_GROUNDING_BATCH_SIZE must be between 1 and 16')
        self.model.batched_grounding_batch_size = self.grounding_batch_size
        self.model._init_new_sam2_state = MethodType(init_tracker_with_bounded_history, self.model)
        # SAM3.0 image weights must never replace SAM3.1 detector/tracker weights.
        self.shared_parameter_bytes = 0
        self.parameter_count = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def start(self, path, metadata=None, frames=None):
        metadata = metadata or inspect_video(path)
        frames = frames or load_video_frames(path, self.model.image_size)
        # Normalize exactly once. Multiplex's NestedTensor currently moves this
        # bounded video tensor to GPU during state construction.
        images = torch.from_numpy(np.stack(frames.frames)).permute(0, 3, 1, 2).float()
        images.div_(255).sub_(0.5).div_(0.5)
        from sam3.model import sam3_multiplex_tracking
        original = sam3_multiplex_tracking.load_resource_as_video_frames
        try:
            sam3_multiplex_tracking.load_resource_as_video_frames = lambda **kwargs: (images, frames.height, frames.width)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                result = self.predictor.handle_request({'type': 'start_session', 'resource_path': path,
                                                        'offload_video_to_cpu': True})
        finally:
            sam3_multiplex_tracking.load_resource_as_video_frames = original
        official_id = result['session_id']
        state = self.predictor._all_inference_states[official_id]['state']
        state['cpu_state_offload'] = len(frames) > 120
        metadata = dict(metadata, frame_count=len(frames), video_model_version='sam3.1',
                        predictor='Sam3MultiplexVideoPredictor', multiplex_count=16)
        return {'state': state, 'metadata': metadata, 'created_at': time.time(), 'has_prompt': False,
                'predictor_session_id': official_id, 'instance_tracking': False}

    @torch.inference_mode()
    def add_prompt(self, session, frame_index, text=None, boxes_xywh=None,
                   box_labels=None, points=None, point_labels=None, obj_id=None):
        ids = session['state']['tracker_metadata'].get('obj_ids_all_gpu', [])
        if points is not None and obj_id not in ids and len(ids) >= MAX_VIDEO_OBJECTS:
            raise ValueError(f'Video session is limited to {MAX_VIDEO_OBJECTS} tracked objects')
        request = {'type': 'add_prompt', 'session_id': session['predictor_session_id'],
                   'frame_index': frame_index, 'text': text, 'bounding_boxes': boxes_xywh,
                   'bounding_box_labels': box_labels, 'points': points, 'point_labels': point_labels,
                   'obj_id': obj_id, 'rel_coordinates': True}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = self.predictor.handle_request(request)
        session['has_prompt'] = True
        session['instance_tracking'] = points is not None
        session['last_frame_index'] = frame_index
        return VideoEngine.format_frame(result['frame_index'], result['outputs'])

    @torch.inference_mode()
    def propagate(self, session, direction, start_frame_index, max_frames):
        if not session['has_prompt']:
            raise ValueError('Add a text, box, or point prompt before propagation')
        count = session['metadata']['frame_count']
        start = start_frame_index
        if start is None:
            start = min(i for i, item in enumerate(session['state']['previous_stages_out']) if item is not None)
        limit = min(max_frames, MAX_VIDEO_FRAMES, count)
        remaining = limit
        for reverse in ([False, True] if direction == 'both' else [direction == 'backward']):
            if remaining <= 0:
                break
            budget = remaining - min(start, limit // 2) if direction == 'both' and not reverse else remaining
            request = {'type': 'propagate_in_video', 'session_id': session['predictor_session_id'],
                       'propagation_direction': 'backward' if reverse else 'forward',
                       'start_frame_index': start, 'max_frame_num_to_track': budget if reverse else budget - 1}
            if session['instance_tracking']:
                # Continue all registered point instances across bounded calls,
                # including frames without a previous semantic prediction.
                ids = session['state']['tracker_metadata'].get('obj_ids_all_gpu', [])
                self.model.add_action_history(session['state'], 'refine',
                                              obj_ids=list(ids), frame_idx=start)
            original_propagate = self.model.propagate_in_video
            order, _ = self.model._get_processing_order(
                session['state'], start, request['max_frame_num_to_track'], reverse)
            if not session['instance_tracking'] and any(
                    index not in session['state']['cached_frame_outputs'] for index in order):
                # A bounded previous request is not a complete-video cache.
                # Keep the official predictor dispatcher while selecting the
                # semantic base pass for frames that have never been processed.
                from sam3.model.sam3_multiplex_tracking import Sam3MultiplexTracking

                def full(model, inference_state, start_frame_idx=None,
                         max_frame_num_to_track=None, reverse=False, output_prob_thresh=0.5):
                    return Sam3MultiplexTracking.propagate_in_video(
                        model, inference_state, start_frame_idx=start_frame_idx,
                        max_frame_num_to_track=max_frame_num_to_track, reverse=reverse,
                        output_prob_thresh=output_prob_thresh)

                self.model.add_action_history(session['state'], 'propagation_full', frame_idx=start)
                self.model.propagate_in_video = MethodType(full, self.model)
            iterator = self.predictor.handle_stream_request(request)
            try:
                while remaining:
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        item = next(iterator, None)
                    if item is None:
                        break
                    session['last_frame_index'] = item['frame_index']
                    remaining -= 1
                    yield VideoEngine.format_frame(item['frame_index'], item['outputs'])
            finally:
                iterator.close()
                self.model.propagate_in_video = original_propagate

    @torch.inference_mode()
    def remove_object(self, session, object_id):
        self.predictor.handle_request({'type': 'remove_object', 'session_id': session['predictor_session_id'],
                                       'obj_id': object_id, 'frame_index': session.get('last_frame_index', 0)})

    @torch.inference_mode()
    def reset(self, session):
        self.predictor.handle_request({'type': 'reset_session', 'session_id': session['predictor_session_id']})
        session['has_prompt'] = False
        session['instance_tracking'] = False

    def close(self, session):
        self.predictor.handle_request({'type': 'close_session', 'session_id': session['predictor_session_id']})
        session['state'].clear()
        gc.collect()
        torch.cuda.empty_cache()
