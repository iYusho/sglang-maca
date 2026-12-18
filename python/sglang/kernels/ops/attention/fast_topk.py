from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.utils.common import is_maca

_logger = logging.getLogger(__name__)
_IS_MACA = is_maca()

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_FAST_TOPK_SUPPORTED_K = (512, 2048)


@cache_once
def _jit_fast_topk_module(topk: int) -> Module:
    """Compile and cache the JIT fast top-k module for a given k."""
    # Checks on the compile key live here, not in `fast_topk`: `cache_once`
    # keys on `topk`, so this runs once per specialisation.
    if topk not in _FAST_TOPK_SUPPORTED_K:
        raise RuntimeError(
            f"Unsupported topk {topk}. Supported: {_FAST_TOPK_SUPPORTED_K}"
        )
    args = make_cpp_args(topk, is_arch_support_pdl())
    return load_jit(
        "fast_topk",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[("fast_topk", f"FastTopKKernel<{args}>::run")],
    )


def fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Per-row top-k selection over a fp32 score matrix.

    Row b selects the `topk` largest values in
    ``score[b, row_starts[b] : row_starts[b] + lengths[b]]`` and returns their
    indices relative to ``row_starts[b]``. Slots beyond ``lengths[b]`` are -1.
    Output order within a row is unspecified (atomic collection order).

    Parameters
    ----------
    score      : CUDA fp32 tensor [B, L]
    lengths    : CUDA int32 tensor [B]
    topk       : number of indices per row; 512 or 2048
    row_starts : optional CUDA int32 tensor [B]; defaults to zeros

    Returns
    -------
    CUDA int32 tensor [B, topk]
    """
    batch, L = score.shape
    if _IS_MACA:
        rs = (
            torch.zeros(batch, dtype=torch.int32, device=score.device)
            if row_starts is None
            else row_starts.to(dtype=torch.int32)
        )
        lens = lengths.to(dtype=torch.int32)
        if not torch.cuda.is_current_stream_capturing():
            min_rs = int(rs.min().item()) if batch else 0
            min_len = int(lens.min().item()) if batch else 0
            max_end = int((rs + lens).max().item()) if batch else 0
            if min_rs < 0 or min_len < 0 or max_end > L:
                _logger.warning(
                    "QSA fast_topk clamping out-of-range bounds: B=%d L=%d min_rs=%d min_len=%d max_end=%d",
                    batch, L, min_rs, min_len, max_end,
                )
                rs = rs.clamp(0, max(L, 0))
                lens = lens.clamp(0, max(L, 0) - rs)
        k = min(topk, L)
        if k == 0:
            return score.new_full((batch, topk), -1, dtype=torch.int32)
        col = torch.arange(L, device=score.device, dtype=torch.int32).unsqueeze(0)
        if row_starts is None:
            valid = col < lens.unsqueeze(1)
        else:
            valid = (col >= rs.unsqueeze(1)) & (col < (rs + lens).unsqueeze(1))
        masked_score = torch.where(valid, score, -float("inf"))
        _, raw_idx = torch.topk(masked_score, k, dim=-1, sorted=False)
        rel_idx = raw_idx.to(torch.int32) - rs.unsqueeze(1)
        rel_idx = torch.where(
            (rel_idx >= 0) & (rel_idx < lens.unsqueeze(1)), rel_idx, -1
        )
        slot = torch.arange(k, device=score.device, dtype=torch.int32).unsqueeze(0)
        use_naive = lens.unsqueeze(1) <= topk
        naive_idx = torch.where(slot < lens.unsqueeze(1), slot, -1)
        idx = torch.where(use_naive, naive_idx, rel_idx)
        if k < topk:
            idx = torch.cat([idx, score.new_full((batch, topk - k), -1, dtype=torch.int32)], dim=1)
        return idx

    if row_starts is None:
        row_starts = torch.zeros(batch, dtype=torch.int32, device=score.device)
    indices = score.new_empty((batch, topk), dtype=torch.int32)

    module = _jit_fast_topk_module(topk)
    module.fast_topk(score, row_starts, indices, lengths)
    return indices
