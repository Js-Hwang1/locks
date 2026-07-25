"""Parity gate: the standalone Quest backend's selection core
(quest.selection.quest_keep_pages) must produce the SAME page keep-mask as the
verified pure-torch reference in packaging/kvpress_quest/quest_press.py
(build_page_envelope + quest_page_scores + quest_num_pages + quest_select) AND
the vLLM monkeypatch reference (quest_plugin.quest_keep_pages).  Pure torch; no
vLLM needed.

Run inside the container:
  PYTHONPATH=/tmp/kvcomp_vllm24:$KVCOMP_ROOT/src python tests/test_quest_backend_selection.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "vllm" / "integration"))
sys.path.insert(0, str(REPO / "packaging" / "kvpress_quest"))

from quest.selection import quest_keep_pages, quest_num_pages  # noqa: E402
import quest_press as qp_ref  # noqa: E402
from quest_plugin import quest_keep_pages as plugin_keep  # noqa: E402


def _ref_keep(Kreal, q, budget, budget_pages, page, min_pages):
    n, L, d = Kreal.shape
    n_pages = (L + page - 1) // page
    m, M = qp_ref.build_page_envelope(Kreal, page)
    scores = qp_ref.quest_page_scores(q, m, M)
    if budget_pages is not None:
        k = min(max(int(min_pages), int(budget_pages)), n_pages)
    else:
        k = qp_ref.quest_num_pages(L, budget, page, min_pages, n_pages)
    return qp_ref.quest_select(scores, k), k


def main() -> None:
    torch.manual_seed(0)
    page, min_pages = 16, 3
    cases = 0
    for n_kv in (1, 2, 8):
        for G in (1, 4, 7):
            for seq_len in (17, 48, 63, 100, 257, 999, 2048):
                for budget, budget_pages in [(256, None), (64, None), (1024, None),
                                             (128, None), (2048, None),
                                             (None, 4), (None, 8), (None, 64)]:
                    b = 256 if budget is None else budget
                    Kreal = torch.randn(n_kv, seq_len, 128)
                    q = torch.randn(n_kv, G, 128)
                    keep_q, k_q = quest_keep_pages(Kreal, q, b, budget_pages, page, min_pages)
                    keep_ref, k_ref = _ref_keep(Kreal, q, b, budget_pages, page, min_pages)
                    keep_pl, k_pl = plugin_keep(Kreal, q, b, budget_pages, page, min_pages)
                    assert k_q == k_ref == k_pl, (n_kv, G, seq_len, budget, budget_pages,
                                                  k_q, k_ref, k_pl)
                    assert torch.equal(keep_q, keep_ref), (
                        f"quest vs quest_press mismatch n_kv={n_kv} G={G} L={seq_len} "
                        f"budget={budget} pages={budget_pages}: "
                        f"{(keep_q ^ keep_ref).sum().item()} pages differ")
                    assert torch.equal(keep_q, keep_pl), (
                        f"quest vs quest_plugin mismatch n_kv={n_kv} G={G} L={seq_len}")
                    cases += 1
    print(f"OK quest.selection == quest_press == quest_plugin on {cases} cases "
          f"(bitwise keep-mask + K)")


if __name__ == "__main__":
    main()
