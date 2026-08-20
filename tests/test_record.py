"""P3 unified-record-arena gates (redesign 3.6.1 / 4.1 K1a).

The record arena collapses the per-field summary slabs into ONE contiguous
384/512 B record per (block, kv-head); the build writes THROUGH strided field
views (same storage), and the K1a record-loader variant of the qi8w score
kernel reads whole rows.  Gates here are the permanent regression net; the
full pre-registered adversarial matrix (shapes x bs x distributions) lives in
scratch_p3/gate_record.py and its results in ours_doc/P3_SCORE_REPORT.md.

Everything is torch.equal (bitwise), matching the P0/P2 discipline.
"""
from __future__ import annotations

import math

import pytest
import torch

import _kit as kit

pytestmark = pytest.mark.kernels

PAGE, D = 16, 128


def test_rki4_record_bytes_pricing(locks_importable):
    """BUG 1: the rki4 summary was priced with quad's 384 B/block-head while
    Rki4State allocates 834 B at d=128/page16 (2.2x under-reserved -> boot
    OOM). record_bytes is the single source of truth for the memplan; assert
    the exact numbers and the page-tiling padding."""
    from locks.selection.rki4_state import record_bytes, record_bytes_padded
    assert record_bytes(128, 16) == 834          # 5d + 10*page + 18 + 2*tagw
    assert record_bytes(256, 16) == 1474
    assert record_bytes(128, 32) == 994
    # (the quad record_layout comparison was dropped with the quad score mode
    # on 2026-07-22; the BUG-1 under-reservation it guarded against can no
    # longer be expressed, since record_bytes is now the ONLY pricing path.)
    # padded record tiles the engine page exactly (register._summary_head_size)
    for page in (16, 32):
        rbp = record_bytes_padded(128, page)
        assert rbp % (page * 2) == 0
        assert rbp >= record_bytes(128, page)


def test_rki4_geometry_validation_no_swallow(locks_importable):
    """BUG 2: unsupported geometry must RAISE (the builder now validates before
    its alloc try/except; an unsupported model must NOT silently run FullKV
    tagged rki4). validate_geometry is torch-free."""
    from locks.selection.rki4_state import Rki4State
    Rki4State.validate_geometry(head_dim=128, G=4, page=16)      # supported
    for kw in (dict(head_dim=96), dict(page=8), dict(G=17), dict(rank=4)):
        args = dict(head_dim=128, G=4, page=16)
        args.update(kw)
        with pytest.raises(AssertionError):
            Rki4State.validate_geometry(**args)


def test_rki4_state_fit_invariant(require_gpu, locks_importable):
    """The allocated slab bytes/layer must equal record_bytes() x n_kv x NB
    (the boot fit-invariant assert that guards against the pricing drifting
    from the allocation again)."""
    from locks.selection.rki4_state import Rki4State, record_bytes
    st = Rki4State("cuda", num_layers=2, num_blocks=64, n_kv=8, G=4,
                   head_dim=128, page=16, max_reqs=1, max_pages=64)
    assert st.bytes_per_layer() == record_bytes(128, 16) * 8 * 64


def test_rki4_mem_config_accepts_summary_cache(locks_importable):
    """config.py admits mem_summary_cache and the hot_ratio knob; rejects an
    out-of-range hot_ratio.  (The score= kwarg was deleted with the variants.)"""
    from locks.config import LocksConfig
    cfg = LocksConfig(variant="mem-kv", budget=0.1,
                      mem_k_only=True, mem_summary_cache=True, hot_ratio=3.0)
    assert cfg.is_mem and cfg.offload_k and cfg.hot_ratio == 3.0
    with pytest.raises(ValueError):
        LocksConfig(variant="fast", hot_ratio=0.0)

