"""Reference scaled dot-product attention for the CoreX deployment."""

import math

import torch
import torch.nn.functional as functional

_original_attention = functional.scaled_dot_product_attention
_QUERY_CHUNK_SIZE = 256


def reference_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    if enable_gqa and query.shape[-3] != key.shape[-3]:
        repeats = query.shape[-3] // key.shape[-3]
        key = key.repeat_interleave(repeats, dim=-3)
        value = value.repeat_interleave(repeats, dim=-3)

    if query.device.type != "cuda":
        return _original_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=False,
        )

    query_length = query.shape[-2]
    if query_length == 0:
        return query.new_empty((*query.shape[:-1], value.shape[-1]))

    factor = 1.0 / math.sqrt(query.shape[-1]) if scale is None else scale
    compute_dtype = torch.promote_types(query.dtype, torch.float32)
    outputs = []
    with torch.autocast("cuda", enabled=False):
        key_float = key.to(compute_dtype)
        value_float = value.to(compute_dtype)
        for start in range(0, query_length, _QUERY_CHUNK_SIZE):
            end = min(start + _QUERY_CHUNK_SIZE, query_length)
            scores = torch.matmul(
                query[..., start:end, :].to(compute_dtype),
                key_float.transpose(-2, -1),
            ) * factor
            if is_causal:
                query_positions = torch.arange(start, end, device=query.device)[:, None]
                key_positions = torch.arange(key.shape[-2], device=query.device)[None, :]
                scores = scores.masked_fill(key_positions > query_positions, float("-inf"))
            if attn_mask is not None:
                mask = attn_mask
                if mask.ndim >= 2 and mask.shape[-2] == query_length:
                    mask = mask[..., start:end, :]
                if mask.dtype == torch.bool:
                    scores = scores.masked_fill(~mask, float("-inf"))
                else:
                    scores = scores + mask.to(compute_dtype)
            weights = torch.softmax(scores, dim=-1)
            weights = torch.nan_to_num(weights, nan=0.0)
            if dropout_p:
                weights = functional.dropout(weights, p=dropout_p, training=True)
            outputs.append(torch.matmul(weights, value_float).to(query.dtype))
    return torch.cat(outputs, dim=-2)


def install_corex_attention():
    torch.backends.cuda.matmul.allow_tf32 = False
    functional.scaled_dot_product_attention = reference_attention
