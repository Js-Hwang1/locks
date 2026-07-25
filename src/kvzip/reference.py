"""Faithful, standalone KVzip context-reconstruction scorer (design B).

Given an HF CausalLM + tokenizer + a prefilled context, reproduce KVzip's importance
scoring and eviction EXACTLY as third_party/kvpress/.../kvzip_press.py, and return the
KEPT-token indices per (layer, KV-head). The vLLM backend (src/kvzip/backend) consumes
this frozen kept-set and sparse-decodes over it -- so selection + decode run in vLLM
while the (inherently ~2-3x) reconstruction scoring is this one-time torch pass.

Algorithm (Kim et al., NeurIPS'25 Oral):
  1. prefill the context (KV cached);
  2. chunk the context; for each chunk feed  [ "Repeat the previous context exactly"
     (+ "...starting with" <prev postfix> for i>0) , suffix , chunk_tokens ]  through the
     model over the cached KV;
  3. per attention layer, score[l,kvh,pos] = max over (GQA group, reconstruction query
     positions) of softmax(Q_recon . K_cached / sqrt d)  at the chunk's cached positions;
  4. sink positions score 1.0; globally evict the lowest-scoring fraction (or per-layer).

This is the parity reference; test_parity.py checks the vLLM path against it.
"""
from __future__ import annotations

import math
from types import MethodType
from typing import Dict, List, Tuple

import torch
from torch import nn
from transformers import AutoTokenizer
from transformers.models.llama.modeling_llama import rotate_half

from .config import KVzipConfig


def _logits_kwarg() -> dict:
    """`num_logits_to_keep` was RENAMED to `logits_to_keep` (transformers 4.49+;
    5.x only has the new spelling).  The old name does not raise -- it lands in
    **kwargs and is dropped -- so the model silently materialises logits for
    EVERY position: 8.4 GB of bf16 logits for a 32K prefill at Llama-3's 128256
    vocab, on top of the KV cache.  Pick the spelling the installed transformers
    actually accepts."""
    import inspect
    from transformers import AutoModelForCausalLM  # noqa: F401  (import guard)
    from transformers.models.llama.modeling_llama import LlamaForCausalLM
    params = inspect.signature(LlamaForCausalLM.forward).parameters
    if "logits_to_keep" in params:
        return {"logits_to_keep": 1}
    assert "num_logits_to_keep" in params, (
        "kvzip scorer: transformers exposes neither logits_to_keep nor "
        "num_logits_to_keep on LlamaForCausalLM.forward; refusing to prefill "
        "with full-vocab logits.")
    return {"num_logits_to_keep": 1}


_LOGITS_KW = _logits_kwarg()


def _prerope_queries(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """q_proj(h) reshaped to (b, n_heads, q, d) -- pre-RoPE, matches kvpress util."""
    b, q, _ = hidden_states.shape
    nH = module.config.num_attention_heads
    d = module.head_dim
    return module.q_proj(hidden_states).view(b, q, nH, d).transpose(1, 2)


class KVzipScorer:
    """Drives an HF model through the reconstruction passes and returns the kept set."""

    def __init__(self, model, cfg: KVzipConfig):
        self.model = model
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(model.config.name_or_path)
        self.score_val = None
        self._cur = (0, 0)          # (start_idx, end_idx) of the chunk being scored
        self._ctx_len = 0
        self._causal = None

    # ---- suffix/prefix from the chat template (question wrapper), once ----------- #
    def _wrappers(self) -> Tuple[int, torch.Tensor]:
        if self.tok.chat_template is None:
            return 0, self.tok.encode("\n", return_tensors="pt", add_special_tokens=False)
        dummy = "dummy context"; sep = "\n" + "#" * len(dummy)
        templ = self.tok.apply_chat_template(
            [{"role": "user", "content": dummy + sep}], add_generation_prompt=True,
            tokenize=False, enable_thinking=False)
        ctx, suffix = templ.split(sep)
        prefix = ctx.split(dummy)[0]
        prefix_len = self.tok.encode(prefix, return_tensors="pt", add_special_tokens=False).shape[-1]
        suffix_ids = self.tok.encode(suffix, return_tensors="pt", add_special_tokens=False)
        return prefix_len, suffix_ids

    def _chunks(self, ctx_ids: torch.Tensor) -> List[torch.Tensor]:
        n = ctx_ids.shape[1]; cs = self.cfg.chunk_size
        if n <= cs:
            return [ctx_ids]
        return [ctx_ids[:, i * cs:(i + 1) * cs] for i in range((n - 1) // cs + 1)
                if ctx_ids[:, i * cs:(i + 1) * cs].shape[1] > 0]

    def _causal_add(self, aw: torch.Tensor, w: int) -> None:
        if self._causal is None or self._causal.size(-1) != w:
            m = torch.full((w, w), torch.finfo(aw.dtype).min, device=aw.device)
            c = torch.arange(w, device=aw.device)
            m.masked_fill_(c < (c + 1).view(w, 1), 0)
            self._causal = m[None, None, None]
        aw[..., -w:, -w:] += self._causal.to(aw.device)

    @staticmethod
    def _cache_kv(cache, li: int):
        """Robust across transformers cache APIs -> (keys, values) tensors + a setter
        that discards the reconstruction chunk's KV (slice back to ctx_len)."""
        if hasattr(cache, "layers"):
            layer = cache.layers[li]
            def setter(nk, nv):
                layer.keys, layer.values = nk, nv
            return layer.keys, layer.values, setter
        def setter(nk, nv):
            cache.key_cache[li], cache.value_cache[li] = nk, nv
        return cache.key_cache[li], cache.value_cache[li], setter

    def _hook(self, module, args, kwargs, output):
        cfg = self.cfg
        h = kwargs["hidden_states"]
        cache = kwargs.get("past_key_values") or kwargs.get("past_key_value")
        keys, values, set_kv = self._cache_kv(cache, int(module.layer_idx))
        b, q, _ = h.shape
        nH = module.config.num_attention_heads
        nKV = module.config.num_key_value_heads
        d = module.head_dim
        G = nH // nKV
        s0, s1 = self._cur
        if getattr(self, "_dbg", False) and int(module.layer_idx) == 0:
            print(f"[dbg] chunk (s0,s1)=({s0},{s1}) q={q} qstart_pos={keys.shape[-2]-q} "
                  f"cache_keylen={keys.shape[-2]} ctx_len={self._ctx_len}", flush=True)
        Q = _prerope_queries(module, h)
        cos, sin = kwargs["position_embeddings"]
        Q = (Q * cos.unsqueeze(1)) + (rotate_half(Q) * sin.unsqueeze(1))
        Q = Q.view(b, nKV, G, q, d)
        sink = min(cfg.n_sink, s0)
        Ksub = torch.cat([keys[:, :, :sink], keys[:, :, s0:s1], keys[:, :, -q:]], dim=2)
        Ksub = Ksub.unsqueeze(2).transpose(-2, -1).contiguous()
        aw = torch.matmul(Q, Ksub) / math.sqrt(d)
        self._causal_add(aw, q)
        aw = torch.softmax(aw, dim=-1)
        if cfg.kvzip_plus:                                   # KVzip+ ||h||/||WoV|| norm
            h_norm = h.norm(dim=-1)                          # (b, q)
            aw = torch.einsum("bhgti,bt->bhgti", aw, 1.0 / h_norm)
            Wo = module.o_proj.weight.transpose(0, 1).view(nKV, G, d, module.config.hidden_size)
            Vsub = torch.cat([values[:, :, :sink], values[:, :, s0:s1], values[:, :, -q:]], dim=2)
            Vsub = Vsub.unsqueeze(2).transpose(-2, -1).contiguous()
            V = Vsub.repeat_interleave(G, dim=2)
            WoV = torch.einsum("hgij,bhgit->bhgtj", Wo, V).norm(dim=-1)
            aw = torch.einsum("bhgit,bhgt->bhgit", aw, WoV)
        aw = aw[..., sink:sink + (s1 - s0)]
        sc = aw.amax(dim=(-3, -2))                          # (b, nKV, chunk_len)
        self.score_val[int(module.layer_idx)][..., s0:s1] = sc
        # discard the reconstruction chunk's appended KV so positions don't drift
        set_kv(keys[:, :, :self._ctx_len], values[:, :, :self._ctx_len])
        return output

    @torch.no_grad()
    def kept_indices(self, input_ids: torch.Tensor) -> Dict[int, list]:
        """Run reconstruction scoring; return {layer -> [LongTensor per kv-head]}
        of KEPT context positions (the ragged format kept_store.save_kept takes).
        Budget B = cfg.budget tokens per (layer, KV-head) on average."""
        cfg = self.cfg
        model = self.model
        dev = model.device
        prefix_len, suffix_ids = self._wrappers()
        input_ids = input_ids.to(dev)
        # initial prefill of the full context
        cache = model(input_ids=input_ids, **_LOGITS_KW).past_key_values
        self._ctx_len = input_ids.shape[1]
        n_layer = model.config.num_hidden_layers
        nKV = model.config.num_key_value_heads
        self.score_val = torch.zeros(n_layer, 1, nKV, self._ctx_len, dtype=model.dtype, device=dev)
        self.score_val[..., :cfg.n_sink] = 1.0

        ctx_ids = input_ids[:, prefix_len:].to("cpu")
        chunks = self._chunks(ctx_ids)
        hooks = [l.self_attn.register_forward_hook(self._hook, with_kwargs=True)
                 for l in model.model.layers]
        try:
            start = prefix_len
            for i, a in enumerate(chunks):
                if i == 0:
                    q = self.tok.encode("\n\nRepeat the previous context exactly.",
                                        return_tensors="pt", add_special_tokens=False)
                else:
                    q = self.tok.encode("\n\nRepeat the part of the previous context exactly, "
                                        "starting with", return_tensors="pt", add_special_tokens=False)
                    q = torch.cat([q, chunks[i - 1][:, -cfg.prev_postfix:]], dim=1)
                self._cur = (start, start + a.shape[1])
                repeat_ids = torch.cat([q, suffix_ids, a], dim=1).to(dev)
                model(input_ids=repeat_ids, past_key_values=cache, **_LOGITS_KW)
                start += a.shape[1]
        finally:
            for hkp in hooks:
                hkp.remove()

        return self.kept_from_scores()

    # ------------------------------------------------------------------ #
    def kept_from_scores(self) -> Dict[int, list]:
        """Evict down to the budget from ``self.score_val``.

        DEFAULT (cfg.layerwise == False) = the official KVzip flagship
        ``--level pair``: ONE threshold over the score flattened across layers
        AND KV-heads (KVScore._threshold does
        ``torch.stack(score, dim=0).reshape(-1)``), so each (layer, KV-head)
        keeps a VARIABLE number of positions -- retrieval heads keep more -- and
        only the MEAN equals the budget.  Total kept is pinned to B*n_layer*nKV
        so the mean is exactly B on our shared tokens-per-(layer,KV-head) axis.

        cfg.layerwise == True is the paper's ``--level pair-uniform`` ABLATION
        (App. C.4, Fig. 16): a per-(layer,KV-head) top-B, uniform head budgets.
        The paper reports it as strictly WORSE than non-uniform.  It is exposed
        for the ablation, and it must never be the arm a KVzip row is drawn from.

        This used to be an if/else whose two branches were IDENTICAL uniform
        top-B, under a comment claiming global-top-k fidelity, i.e. the flagship
        setting silently ran the failing ablation.  The runner
        (vllm/integration/run_kvzip_ruler.py) had already been fixed in place to
        do the real global top-k and threw this return value away; the two now
        agree so there is one definition of the method.
        """
        cfg = self.cfg
        assert self.score_val is not None, "score_val is empty: run the scorer first"
        sv = self.score_val[:, 0]                            # (n_layer, nKV, L)
        n_layer, nKV, L = sv.shape
        B = min(cfg.budget, L)
        kept: Dict[int, list] = {}
        if cfg.layerwise:                                    # pair-uniform ABLATION
            for l in range(n_layer):
                idx = sv[l].topk(B, dim=-1).indices          # (nKV, B)
                idx = idx.sort(dim=-1).values.cpu()
                kept[l] = [idx[kv] for kv in range(nKV)]
            return kept
        flat = sv.reshape(-1)                                # pair (FLAGSHIP)
        total = min(B * n_layer * nKV, flat.numel())
        mask = torch.zeros(flat.numel(), dtype=torch.bool, device=flat.device)
        mask[flat.topk(total).indices] = True
        mask = mask.view(n_layer, nKV, L)
        for l in range(n_layer):
            kept[l] = [torch.nonzero(mask[l, kv]).flatten().sort().values.cpu()
                       for kv in range(nKV)]
        return kept
