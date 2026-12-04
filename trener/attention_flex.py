"""FlexAttention path of the packed row: one kernel per attention layer instead of per-document SDPA calls.

`trener.attention` computes the attention of a packed row as a loop of per-document (or per-bucket) SDPA
calls: K/V are expanded by `repeat_kv`, short documents are gathered into padded buckets and scattered back.
`torch.nn.attention.flex_attention` replaces all of it with a single fused kernel per layer: the document
boundaries and the causal (and sliding-window) constraint live in the score mask itself, so there is nothing
to gather, pad or repeat — head groups are read directly (`enable_gqa`).

The `BlockMask` of a row depends only on its document layout and the sliding window, so it is cached and
shared by every attention layer of the row (and by the recomputation of gradient checkpointing). Mask
creation is compiled (`_compile=True`): ~0.5 ms once per row layout instead of ~4.5 ms.

CUDA + Triton only; everything else falls back to the reference path of `trener.attention`.
"""

from __future__ import annotations

import warnings
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import torch

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except ImportError:  # torch < 2.5 — the reference path stays
    create_block_mask = None  # type: ignore[assignment]
    flex_attention = None  # type: ignore[assignment]

#: Masks of recent row layouts: `(document lengths, sliding window or 0, device)` — reused by every layer.
_CACHE_SIZE = 32

_MASKS: OrderedDict[tuple[tuple[int, ...], int, str], Any] = OrderedDict()
_compiled_flex: Any = None
_failed = False


def flex_attention_applies(device: torch.device) -> bool:
    """`True` if the flex path can run here: CUDA, a torch with `flex_attention` and Triton."""
    if device.type != "cuda" or flex_attention is None:
        return False
    try:
        from torch.utils._triton import has_triton

        return bool(has_triton())
    except Exception:
        return False


def _compiled() -> Any:
    """`torch.compile`d kernel, built once per process."""
    global _compiled_flex
    if _compiled_flex is None:
        _compiled_flex = torch.compile(flex_attention)
    return _compiled_flex


def _block_mask(lengths: tuple[int, ...], window: int, device: torch.device) -> Any:
    """Document-causal `BlockMask` of the row: key `j` is visible to query `i` inside one document
    if `j ≤ i` (and `i − W < j` for a sliding window). Cached per row layout; built compiled."""
    key = (lengths, window, str(device))
    mask = _MASKS.get(key)
    if mask is not None:
        _MASKS.move_to_end(key)
        return mask
    total = sum(lengths)
    # document id of every position of the row; the mask closes over it — one compilation per layout
    ids = torch.repeat_interleave(
        torch.arange(len(lengths), device=device),
        torch.tensor(lengths, device=device),
    )
    if window:

        def mask_mod(b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
            return (ids[q] == ids[kv]) & (kv <= q) & (q - kv < window)

    else:

        def mask_mod(b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
            return (ids[q] == ids[kv]) & (kv <= q)

    mask = create_block_mask(mask_mod, 1, 1, total, total, device=device, _compile=True)
    _MASKS[key] = mask
    while len(_MASKS) > _CACHE_SIZE:
        _MASKS.popitem(last=False)
    return mask


def document_attention_flex(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: Sequence[int],
    sliding_window: int | None,
    scaling: float | None,
) -> tuple[torch.Tensor, None]:
    """Causal attention inside each document of the row `[1, H, T, D]` as one flex kernel.

    The head groups are read without `repeat_kv` (`enable_gqa`); a short document needs no padding, so
    there is neither bucketing nor scattering. The sliding-window constraint is part of the mask —
    for a document shorter than the window it changes nothing, exactly as in the reference path.
    Dropout is unsupported by flex attention; the caller falls back for `dropout != 0`.
    """
    lengths = tuple(int(length) for length in documents)
    window = int(sliding_window) if sliding_window else 0
    mask = _block_mask(lengths, window, query.device)
    groups = query.shape[1] != key.shape[1]
    output = _compiled()(query, key, value, block_mask=mask, scale=scaling, enable_gqa=groups)
    return output.transpose(1, 2).contiguous(), None


def warn_once(message: str) -> None:
    """One warning per process: a permanent fallback is silent otherwise."""
    global _failed
    if not _failed:
        _failed = True
        warnings.warn(message, RuntimeWarning, stacklevel=2)


__all__ = ["document_attention_flex", "flex_attention_applies", "warn_once"]
