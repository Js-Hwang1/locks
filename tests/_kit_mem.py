"""Test kit for the MEM tiered decode (locks.tier.decode_mem).

Pieces, all LOCAL to the tests by design (the mem tests must not depend on the
sibling fast-path selector implementation; the ONLY shared contract is the
``st.page_table`` / ``st.page_cnt`` interface):

  * :func:`exact_page_scores`   fp32 group-maxed logsumexp page masses from K
                                (the quantity the production quad/r8 scores
                                approximate) + the per-(head,g) normalized
                                masses used for the retained-mass metric.
  * :func:`ref_static_select`   the static fixed-b top-b selection (the only
                                budget path; mirrors selection/select.py, sink +
                                window + partial tail FORCED into every unit).
                                The mem tiered decode is selection-agnostic --
                                it just gathers ``st.page_table`` / ``page_cnt``
                                -- so these bitwise-vs-resident gates drive it
                                over the static selection's per-unit counts.
  * :class:`TierSim`            drives a real ``locks.tier.Tier`` through
                                chunked prefill + decode steps exactly like
                                the builder/impl pair does (begin_step ->
                                write_kv scatter -> gather -> decode), keeping
                                a RESIDENT mirror cache written with the same
                                bytes so mem-vs-resident is byte-comparable.
"""
from __future__ import annotations

import math
from collections import namedtuple

import torch

DEV = "cuda"
torch.set_grad_enabled(False)

Selection = namedtuple("Selection", "page_table page_cnt b_u")


# --------------------------------------------------------------------------- #
# Exact page scores (fp32) -- the selection input + the retained-mass metric.  #
# --------------------------------------------------------------------------- #
def exact_page_scores(K_r: torch.Tensor, q_r: torch.Tensor, seq_len: int,
                      page: int, scale: float):
    """fp32 page scores for ONE request, ONE layer.

    ``K_r`` (n_kv, T>=seq_len, d) logical-order keys; ``q_r`` (n_kv*G, d).
    Returns (score, mass): ``score`` (n_kv, npg) = group-maxed per-page
    logsumexp (what the production score approximates); ``mass`` (n_kv, G,
    npg) = per-(kv, g) softmax-normalized page masses (sums to 1 over pages),
    the retained-mass evaluation weights."""
    n_kv = K_r.shape[0]
    d = K_r.shape[-1]
    G = q_r.shape[0] // n_kv
    npg = (seq_len + page - 1) // page
    logits = torch.einsum("kgd,ktd->kgt", q_r.view(n_kv, G, d).float(),
                          K_r[:, :seq_len].float()) * scale
    pad = npg * page - seq_len
    if pad:
        logits = torch.nn.functional.pad(logits, (0, pad), value=float("-inf"))
    lse = torch.logsumexp(logits.view(n_kv, G, npg, page), dim=-1)
    mass = torch.softmax(lse, dim=-1)                    # (n_kv, G, npg)
    score = lse.max(dim=1).values                        # group-max (n_kv, npg)
    return score, mass


def retained_mass(mass: torch.Tensor, kept_pages) -> float:
    """Mean over (kv, g) of the normalized attention mass covered by
    ``kept_pages`` (list of per-kv-head page-id lists). ``mass`` (n_kv,G,npg)."""
    n_kv, G, npg = mass.shape
    tot = 0.0
    for kv in range(n_kv):
        idx = torch.tensor([p for p in kept_pages[kv] if p < npg],
                           device=mass.device, dtype=torch.long)
        tot += float(mass[kv, :, idx].sum(dim=-1).mean())
    return tot / n_kv


# --------------------------------------------------------------------------- #
# Static-b parameters (mirror selection/select.py::_derive_params_kernel).     #
# --------------------------------------------------------------------------- #
def static_params(seq_len: int, page: int, budget: float, sink: int, win: int):
    """(npg, n_sel_hi, b) for one request; fp64 ceil like the kernel."""
    npg = (seq_len + page - 1) // page
    nsh = npg - win
    nsel = nsh - sink
    b = int(min(max(math.ceil(float(budget) * nsel), 1), max(nsel, 1)))
    return npg, nsh, b


def _always_pages(npg: int, nsh: int, sink: int):
    return list(range(0, sink)) + list(range(nsh, npg))


# --------------------------------------------------------------------------- #
# Reference STATIC selection (per-unit fixed-b top-b; the only budget path).   #
# --------------------------------------------------------------------------- #
def ref_static_select(scores, seq_lens, page: int, budget: float, sink: int,
                      win: int, max_pages: int, *, device=DEV):
    """Static fixed-b selection at the per-request total (mirrors
    selection/select.py: per-unit top-b over [sink, nsh) + always mask).
    Returns dict layer -> :class:`Selection` (b_u == b everywhere)."""
    layers = sorted(scores.keys())
    R = scores[layers[0]].shape[0]
    n_kv = scores[layers[0]].shape[1]
    out = {l: Selection(
        torch.full((R, n_kv, max_pages), -1, dtype=torch.int32, device=device),
        torch.zeros((R, n_kv), dtype=torch.int32, device=device),
        torch.zeros((R, n_kv), dtype=torch.int32, device=device))
        for l in layers}
    for r in range(R):
        sl = int(seq_lens[r])
        if sl <= 0:
            continue
        npg, nsh, b = static_params(sl, page, budget, sink, win)
        nsel = nsh - sink
        always = _always_pages(npg, nsh, sink)
        if nsel <= 1:
            allp = torch.arange(npg, dtype=torch.int32, device=device)
            for l in layers:
                out[l].page_table[r, :, :npg] = allp
                out[l].page_cnt[r, :] = npg
            continue
        for l in layers:
            for kv in range(n_kv):
                s = scores[l][r, kv, sink:nsh].float()
                top = torch.topk(s, b).indices + sink
                pages = sorted(set(always) | set(top.tolist()))
                n = len(pages)
                out[l].page_table[r, kv, :n] = torch.tensor(
                    pages, dtype=torch.int32, device=device)
                out[l].page_cnt[r, kv] = n
                out[l].b_u[r, kv] = b
    return out


def selection_sets(sel: Selection, r: int, n_kv: int):
    """Per-kv-head kept-page lists for request ``r``."""
    return [sel.page_table[r, kv, :int(sel.page_cnt[r, kv])].tolist()
            for kv in range(n_kv)]


# --------------------------------------------------------------------------- #
# TierSim -- chunked-prefill + decode lifecycle against a resident mirror.     #
# --------------------------------------------------------------------------- #
class TierSim:
    """Drive a real Tier exactly like the builder/impl pair.

    Per step (chunked prefill or decode):
      1. ``tier.begin_step``  (host lifecycle: invalidate/flush/alloc)
      2. ``tier.write_kv``    (in-graph scatter of this step's K/V into staging)
         + the SAME bytes into the resident mirror ``self.cache[l]``
    so at any decode step the tier's 3-way union serves byte-identical K/V to
    the mirror, and ``mem_dynamic_decode`` vs the resident decode is a strict
    matched-batch (matched-mns) equality gate.

    ``K_full``/``V_full``: (R, L, n_kv, T, d) bf16 token streams (synthetic or
    real-model K), per layer. ``offload_k`` builds a mem-kv tier (K+V through
    the tier); False = mem-v (K resident from the mirror)."""

    def __init__(self, seq0, n_decode: int, *, L=2, n_kv=8, G=4, d=128,
                 page=16, hot_slots=256, chunk=512, offload_k=True, seed=0,
                 K_full=None, V_full=None, dev=DEV, max_pool_gb=64.0,
                 v_blocks=None):
        from locks.tier import Tier
        torch.manual_seed(seed)
        self.R = R = len(seq0)
        self.L, self.n_kv, self.G, self.d, self.page = L, n_kv, G, d, page
        self.chunk = chunk
        self.offload_k = offload_k
        self.dev = dev
        self.scale = d ** -0.5
        tmax = [s + n_decode for s in seq0]
        npg = [(t + page - 1) // page for t in tmax]
        self.MP = max(npg) + 2
        NB = sum(npg) + 8
        self.NB = NB
        # non-identity disjoint block tables (vLLM-style physical indirection)
        perm = torch.randperm(NB, device=dev)
        self.bt = torch.zeros(R, self.MP, dtype=torch.int32, device=dev)
        off = 0
        for r in range(R):
            self.bt[r, :npg[r]] = perm[off:off + npg[r]].int()
            off += npg[r]
        # token streams (bf16), PER LAYER. Real K may be fp16 -> cast once;
        # the bytes are then fixed (tier and mirror read the same tensor).
        if K_full is None:
            K_full = torch.randn(R, L, n_kv, max(tmax), d, device=dev,
                                 dtype=torch.bfloat16) * 0.5
        if V_full is None:
            V_full = torch.randn(R, L, n_kv, max(tmax), d, device=dev,
                                 dtype=torch.bfloat16) * 0.5
        self.K_full = K_full.to(device=dev, dtype=torch.bfloat16)
        self.V_full = V_full.to(device=dev, dtype=torch.bfloat16)
        # resident mirror caches, one per layer: (NB, 2, page, n_kv, d)
        self.cache = [torch.zeros(NB, 2, page, n_kv, d, device=dev,
                                  dtype=torch.bfloat16) for _ in range(L)]
        self.tier = Tier(num_layers=L, num_blocks=NB, n_kv=n_kv, page=page,
                         d=d, hot_slots=hot_slots, max_reqs=R,
                         max_pages=self.MP, max_tokens=chunk * R + 8,
                         dtype=torch.bfloat16, device=dev,
                         v_blocks=v_blocks, max_pool_gb=max_pool_gb,
                         offload_k=offload_k)
        self.sl = [0] * R
        self.seq0 = list(seq0)

    # ---- one engine step: begin_step + write path (tier AND mirror) ------- #
    def _advance(self, qls):
        R, L, page = self.R, self.L, self.page
        dev = self.dev
        sl_new = [self.sl[r] + qls[r] for r in range(R)]
        n_tok = sum(qls)
        qsl = torch.zeros(R + 1, dtype=torch.int32, device=dev)
        qsl[1:] = torch.cumsum(torch.tensor(qls, dtype=torch.int32,
                                            device=dev), 0)
        sl_t = torch.tensor(sl_new, dtype=torch.int32, device=dev)
        self.tier.begin_step(self.bt, sl_t, qsl, max(max(qls), 1), n_tok)
        # flat (token -> request, position) index for this step
        reqs = torch.repeat_interleave(
            torch.arange(R, device=dev),
            torch.tensor(qls, device=dev))
        pos = torch.cat([
            torch.arange(sl_new[r] - qls[r], sl_new[r], device=dev)
            for r in range(R)]) if n_tok else torch.zeros(0, dtype=torch.long,
                                                          device=dev)
        if n_tok:
            blk = self.bt[reqs, (pos // page).long()].long()
            posp = (pos % page).long()
            for l in range(L):
                keyt = self.K_full[reqs, l, :, pos, :]     # (n_tok, n_kv, d)
                valt = self.V_full[reqs, l, :, pos, :]
                self.cache[l][blk, 0, posp] = keyt         # mirror K
                self.cache[l][blk, 1, posp] = valt         # mirror V
                self.tier.write_kv(l, valt.contiguous(), n_tok,
                                   key=keyt.contiguous()
                                   if self.offload_k else None)
        self.sl = sl_new
        self.sl_t = sl_t
        return sl_t

    def prefill(self):
        """Chunked prefill of the whole prompt (chunk tokens/request/step)."""
        while any(self.sl[r] < self.seq0[r] for r in range(self.R)):
            qls = [min(self.chunk, self.seq0[r] - self.sl[r])
                   for r in range(self.R)]
            self._advance(qls)

    def decode_advance(self):
        """One decode step's write path (all requests, 1 token each)."""
        return self._advance([1] * self.R)

    # ---- per-layer selection scores off the CURRENT state ----------------- #
    def layer_scores(self, l: int, q: torch.Tensor):
        """(scores (R,n_kv,MP) fp32 [-inf padded], masses list per request)."""
        R, n_kv, MP = self.R, self.n_kv, self.MP
        scores = torch.full((R, n_kv, MP), float("-inf"), device=self.dev)
        masses = []
        for r in range(R):
            sc, ms = exact_page_scores(self.K_full[r, l, :, :self.sl[r]],
                                       q[r], self.sl[r], self.page, self.scale)
            scores[r, :, :sc.shape[-1]] = sc
            masses.append(ms)
        return scores, masses

    def assert_invariants(self):
        qsl = torch.zeros(self.R + 1, dtype=torch.int32, device=self.dev)
        qsl[1:] = torch.arange(1, self.R + 1, dtype=torch.int32,
                               device=self.dev)
        self.tier.assert_invariants(self.bt, self.sl_t, qsl)
