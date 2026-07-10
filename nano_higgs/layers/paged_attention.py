# SPDX-License-Identifier: Apache-2.0
"""Paged-KV attention for true continuous batching.

Why this exists: HF's `StaticCache.update()` computes ONE shared
`cumulative_length` scalar per layer and writes every batch row at the SAME
position via `index_copy_` (verified by reading `StaticLayer.update` source).
That means a dense HF backbone call assumes the WHOLE batch is at one shared
position -- there's no way for request A (at generation step 50) and request
B (freshly admitted, step 0) to share a decode step. Real continuous batching
needs each request to carry its OWN position, which needs a cache indexed by
(request, position) independently -- i.e. paged attention (vLLM/sglang-style),
not a dense `[B, H, S, D]` tensor.

`flashinfer` (already a serving dependency here, and what sglang itself uses)
provides exactly this: a page-table KV layout plus a
`BatchPrefillWithPagedKVCacheWrapper` that natively unifies prefill (many new
tokens) and decode (one new token) into a single "extend" call -- some
requests in the batch can be doing a fresh prefill while others take a single
decode step, all in one `plan()`/`run()` pair per layer. That's the primitive
`engine/continuous_scheduler.py` is built on.
"""

from __future__ import annotations

import torch

try:
    import flashinfer
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Continuous batching needs flashinfer (pip install flashinfer); "
        "it's already a transitive dep of the sglang-omni env this project "
        "targets."
    ) from exc


class PagedKVPool:
    """Fixed pool of KV pages, one big tensor per layer.

    Layout matches flashinfer's expected `kv_cache_at_layer[i]` shape:
    ``[max_num_pages, 2, page_size, num_kv_heads, head_dim]`` (dim 1: 0=K,1=V).
    A simple free-list allocator hands out pages to requests on demand;
    `PageTable` (below) tracks which pages belong to which request.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = 16,
        max_num_pages: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.page_size = page_size
        self.max_num_pages = max_num_pages
        self.device = device
        self.kv_cache = [
            torch.zeros(
                max_num_pages, 2, page_size, num_kv_heads, head_dim,
                device=device, dtype=dtype,
            )
            for _ in range(num_layers)
        ]
        self._free_pages = list(range(max_num_pages))

    @property
    def num_free_pages(self) -> int:
        return len(self._free_pages)

    def alloc(self, n: int) -> list[int]:
        if n == 0:
            # `list[-0:]` == `list[0:]` (the WHOLE list) in Python, since
            # -0 == 0 -- NOT an empty slice like you'd want for "allocate
            # nothing". Must special-case, or every zero-page request (the
            # common case -- new pages are only needed once every
            # `page_size` tokens) silently steals AND deletes every
            # remaining free page.
            return []
        if n > len(self._free_pages):
            raise RuntimeError(
                f"PagedKVPool exhausted: need {n} pages, {len(self._free_pages)} free"
            )
        pages = self._free_pages[-n:]
        del self._free_pages[-n:]
        return pages

    def free(self, pages: list[int]) -> None:
        self._free_pages.extend(pages)


class PageTable:
    """Per-request page list + current occupied length (in tokens)."""

    def __init__(self, page_size: int) -> None:
        self.page_size = page_size
        self.pages: list[int] = []
        self.length = 0  # tokens actually written so far

    @property
    def last_page_len(self) -> int:
        if self.length == 0:
            return 0
        rem = self.length % self.page_size
        return rem if rem != 0 else self.page_size

    def pages_needed_for(self, new_length: int) -> int:
        import math
        return max(0, math.ceil(new_length / self.page_size) - len(self.pages))


def build_extend_metadata(
    requests: list[tuple[PageTable, int]], device: str
) -> dict[str, torch.Tensor]:
    """Build the flashinfer plan() inputs for a mixed prefill+decode ("extend")
    batch. ``requests`` is a list of ``(page_table, num_new_tokens)`` -- decode
    steps pass ``num_new_tokens=1``, fresh admissions pass the full prompt
    length. Caller must have already grown each page_table (via the pool) to
    cover ``old_length + num_new_tokens`` BEFORE calling this.
    """
    qo_lens = [n for _, n in requests]
    qo_indptr = torch.tensor([0, *torch.cumsum(torch.tensor(qo_lens), 0).tolist()],
                              dtype=torch.int32, device=device)

    kv_indices: list[int] = []
    kv_indptr = [0]
    kv_last_page_len = []
    batch_indices: list[int] = []
    positions: list[int] = []
    for i, (pt, n_new) in enumerate(requests):
        kv_indices.extend(pt.pages)
        kv_indptr.append(len(kv_indices))
        kv_last_page_len.append(pt.last_page_len)
        old_len = pt.length - n_new  # length BEFORE this call's new tokens
        for j in range(n_new):
            batch_indices.append(i)
            positions.append(old_len + j)

    return {
        "qo_indptr": qo_indptr,
        "kv_indptr": torch.tensor(kv_indptr, dtype=torch.int32, device=device),
        "kv_indices": torch.tensor(kv_indices, dtype=torch.int32, device=device),
        "kv_last_page_len": torch.tensor(kv_last_page_len, dtype=torch.int32, device=device),
        "batch_indices": torch.tensor(batch_indices, dtype=torch.int32, device=device),
        "positions": torch.tensor(positions, dtype=torch.int32, device=device),
    }


def build_position_ids(requests: list[tuple[PageTable, int]], device: str) -> torch.Tensor:
    """Flat position-id tensor matching `build_extend_metadata`'s token order:
    for each request, ``arange(old_length, old_length + num_new)`` (global,
    0-indexed positions -- what RoPE needs), concatenated in request order."""
    parts = []
    for pt, n_new in requests:
        old_len = pt.length - n_new
        parts.append(torch.arange(old_len, old_len + n_new, device=device, dtype=torch.long))
    return torch.cat(parts, dim=0)
