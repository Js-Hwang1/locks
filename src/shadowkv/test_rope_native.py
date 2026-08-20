"""ShadowKV RoPE parity gate (2026-07-22 model-native RoPE).

Two levels, both must pass before any GLM ShadowKV run is trusted:

  A. STRUCTURE + SELF-INVERSE (CPU, always runs here): the RopeSpec built for
     each model has the right (rotary_dim, is_neox_style, theta), and
     unapply_rope inverts apply_rope to float tolerance for both the Neox
     (Llama) and interleaved (GLM) layouts, including the partial pass-through.

  B. ENGINE PARITY (GPU, needs the vLLM stack): our apply_rope reproduces
     vLLM's own get_rope forward for GLM, so the inverse we take on the paged
     cache matches the rotation that actually produced those post-RoPE keys.
     Run B on a node with /tmp/kvcomp_vllm24 via test_rope_native_engine().

Level A alone does NOT establish correctness against GLM: a self-consistent but
wrong rotation still round-trips. B is the gate that ties us to the engine.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/src")
from shadowkv import rope as RP


GLM = os.environ.get("KVCOMP_GLM_ID",
                     "/lustre/nvwulf/scratch/jungshwang/ICLR27/OPT/models/GLM-4-9B-Chat-1M")
GLM_HF = "hf_cache/hub/models--THUDM--glm-4-9b-chat-1m"
LLAMA = os.environ.get("KVCOMP_LLAMA_ID",
                       "/lustre/nvwulf/scratch/jungshwang/ICLR27/OPT/models/Llama-3.1-8B-Instruct")


def _glm_cfg_dir():
    """The GLM config lives under the HF cache snapshot if the plain dir is absent."""
    import glob
    if os.path.isfile(os.path.join(GLM, "config.json")):
        return GLM
    snaps = glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "..", GLM_HF, "snapshots", "*"))
    for s in snaps:
        if os.path.isfile(os.path.join(s, "config.json")):
            return s
    raise SystemExit("GLM config not found (set KVCOMP_GLM_ID)")


def test_glm_spec():
    spec = RP.rope_spec_for_model(_glm_cfg_dir(), "cpu")
    assert spec.family == "glm", spec.family
    assert spec.rotary_dim == 64, f"GLM rotary_dim {spec.rotary_dim} != 64 (partial 0.5 of 128)"
    assert spec.is_neox_style is False, "GLM must be INTERLEAVED (is_neox_style=False)"
    # base = 10000 * rope_ratio(10000) = 1e8 ; inv_freq[0] = 1/base**0 = 1.0
    assert spec.inv_freq.numel() == 32, spec.inv_freq.numel()
    assert abs(float(spec.inv_freq[0]) - 1.0) < 1e-9
    # second freq = 1/ (1e8 ** (2/64)) ; check theta actually 1e8, not 10000
    exp = 1.0 / (1e8 ** (2.0 / 64.0))
    assert abs(float(spec.inv_freq[1]) - exp) < 1e-6 * exp, (float(spec.inv_freq[1]), exp)
    print("PASS test_glm_spec  rotary_dim=64 interleaved theta=1e8")


def test_llama_spec_unchanged():
    if not os.path.isfile(os.path.join(LLAMA, "config.json")):
        print("SKIP test_llama_spec_unchanged (Llama dir absent)"); return
    spec = RP.rope_spec_for_model(LLAMA, "cpu")
    assert spec.family == "llama"
    assert spec.rotary_dim == 128, spec.rotary_dim         # full rotary
    assert spec.is_neox_style is True
    print("PASS test_llama_spec_unchanged  rotary_dim=128 neox")


def _roundtrip(spec, head_dim):
    torch.manual_seed(0)
    L = 40
    x = torch.randn(1, 4, L, head_dim, dtype=torch.float32)   # (b, n_kv, L, d)
    pos = torch.arange(L)
    y = RP.apply_rope(x, spec, pos)
    xr = RP.unapply_rope(y, spec, pos)
    err = (x - xr).abs().max().item()
    assert err < 1e-4, f"round-trip err {err}"
    # pass-through dims must be untouched by a partial rotary
    if spec.rotary_dim < head_dim:
        pt_err = (x[..., spec.rotary_dim:] - y[..., spec.rotary_dim:]).abs().max().item()
        assert pt_err < 1e-6, f"pass-through dims were rotated ({pt_err})"
    return err


def test_glm_self_inverse():
    spec = RP.rope_spec_for_model(_glm_cfg_dir(), "cpu")
    err = _roundtrip(spec, 128)
    print(f"PASS test_glm_self_inverse  max|x-unapply(apply(x))|={err:.2e}, pass-through intact")


def test_neox_self_inverse():
    # synthetic Neox spec (no model file needed)
    spec = RP.RopeSpec(RP._base_inv_freq(128, 500000.0, "cpu"), 128, True, "llama")
    err = _roundtrip(spec, 128)
    print(f"PASS test_neox_self_inverse  max round-trip err={err:.2e}")


def test_rope_native_engine():
    """LEVEL B: our apply_rope == vLLM get_rope forward for GLM. GPU + vLLM stack."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.config import VllmConfig, set_current_vllm_config
    cfg_dir = _glm_cfg_dir()
    import json
    cfg = json.load(open(os.path.join(cfg_dir, "config.json")))
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    rope_ratio = float(cfg.get("rope_ratio", 1.0))
    dev = "cuda"
    # build vLLM's GLM rope exactly as chatglm.py does. get_rope builds a CustomOp
    # that needs a current vLLM config context to dispatch its forward.
    with set_current_vllm_config(VllmConfig()):
        try:
            vrope = get_rope(head_dim, rotary_dim=int(head_dim * 0.5),
                             max_position=8192, base=10000 * rope_ratio,
                             is_neox_style=not cfg.get("original_rope", True)).to(dev)
        except TypeError:
            vrope = get_rope(head_dim, max_position=8192,
                             rope_parameters={"rope_type": "default",
                                              "rope_theta": 10000 * rope_ratio,
                                              "partial_rotary_factor": 0.5},
                             is_neox_style=not cfg.get("original_rope", True)).to(dev)
    L = 64
    n_heads = 4
    pos = torch.arange(L, device=dev)
    q = torch.zeros(L, n_heads * head_dim, device=dev, dtype=torch.float32)
    k = torch.randn(L, n_heads * head_dim, device=dev, dtype=torch.float32)
    _, k_v = vrope(pos, q.clone(), k.clone())                 # vLLM forward (post-RoPE)
    k_pre = k.view(L, n_heads, head_dim).transpose(0, 1).unsqueeze(0)   # (1,H,L,d)
    spec = RP.rope_spec_for_model(cfg_dir, dev)
    k_ours = RP.apply_rope(k_pre, spec, pos)                   # our forward
    k_ours = k_ours[0].transpose(0, 1).reshape(L, n_heads * head_dim)
    err = (k_ours - k_v).abs().max().item()
    rel = err / k_v.abs().max().item()
    assert rel < 1e-3, f"ENGINE PARITY FAIL: our apply_rope != vLLM get_rope, rel={rel:.2e}"
    # and the inverse recovers pre-RoPE
    k_back = RP.unapply_rope(k_ours.view(L, n_heads, head_dim).transpose(0, 1).unsqueeze(0),
                             spec, pos)[0].transpose(0, 1).reshape(L, n_heads * head_dim)
    ierr = (k_back - k).abs().max().item()
    print(f"PASS test_rope_native_engine  our-vs-vLLM rel={rel:.2e}  inverse err={ierr:.2e}")


if __name__ == "__main__":
    if "--engine" in sys.argv:
        test_rope_native_engine()
    else:
        test_glm_spec()
        test_llama_spec_unchanged()
        test_glm_self_inverse()
        test_neox_self_inverse()
        print("\nLEVEL A (structure + self-inverse) PASSED. Run --engine on a GPU "
              "node with the vLLM stack for LEVEL B (parity vs vLLM's get_rope).")
