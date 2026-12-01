"""Widen a one-frame Dukki actor checkpoint to DUKKI_HISTORY frames, for a fine-tune.

    uv run python scripts/dukki_widen_history.py IN.pt OUT.pt --frames 4

The actor's 61 inputs (tasks/symmetry.py) become, with history on joint_pos, joint_vel and actions
(tasks/dukki.py, 15), each of those three terms repeated ``frames`` times, oldest first, the current
tick last (mjlab's term-major flattening). The current tick's columns keep their weights; the past
ticks' start at zero, with the observation normaliser's mean and variance copied from the current
tick's (past ticks have the same statistics), so the widened actor acts exactly as the old one until
training moves the new weights. The optimiser's Adam moments are widened the same way: zero first
moment, the current tick's second moment, so the first steps on the new weights are of the usual size.
The critic is left as it is (no history). OUT goes in a run folder of its own, for
``--agent.load-run``.
"""
import argparse
from pathlib import Path

import torch

#: (term, size) in the actor's one-frame order (61 in all).
LAYOUT = [("base_ang_vel", 3), ("projected_gravity", 3), ("joint_pos", 14), ("joint_vel", 14),
          ("actions", 14), ("command", 3), ("head_command", 4), ("body_command", 6)]
HISTORY_TERMS = ("joint_pos", "joint_vel", "actions")


def column_map(frames: int) -> tuple[list[int], list[bool], int]:
    """For every widened input column: the one-frame column it copies statistics from, and whether
    it is the current tick (keeps its weights)."""
    src, current, old = [], [], 0
    for name, size in LAYOUT:
        n = frames if name in HISTORY_TERMS else 1
        for k in range(n):
            src += list(range(old, old + size))
            current += [k == n - 1] * size
        old += size
    assert old == 61
    return src, current, len(src)


def widen(t: torch.Tensor, src: list[int], current: list[bool], dim: int, keep_past: bool) -> torch.Tensor:
    out = t.index_select(dim, torch.tensor(src)).clone()
    if not keep_past:
        past = torch.tensor([not c for c in current])
        idx = [slice(None)] * t.dim()
        idx[dim] = past
        out[tuple(idx)] = 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, required=True)
    a = ap.parse_args()
    src, current, width = column_map(a.frames)

    ck = torch.load(a.inp, map_location="cpu", weights_only=False)
    actor = ck["actor_state_dict"]
    w0 = actor["mlp.0.weight"]
    assert w0.shape[1] == 61, f"expected a 61-input actor, got {tuple(w0.shape)}"
    for k in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
        actor[k] = widen(actor[k], src, current, 1, keep_past=True)
    actor["mlp.0.weight"] = widen(w0, src, current, 1, keep_past=False)

    hits = 0
    for state in ck["optimizer_state_dict"]["state"].values():
        if state.get("exp_avg") is not None and tuple(state["exp_avg"].shape) == tuple(w0.shape):
            state["exp_avg"] = widen(state["exp_avg"], src, current, 1, keep_past=False)
            state["exp_avg_sq"] = widen(state["exp_avg_sq"], src, current, 1, keep_past=True)
            hits += 1
    assert hits == 1, f"found {hits} optimiser states shaped like the actor's first layer"

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.out)
    print(f"{a.inp} -> {a.out}: actor inputs 61 -> {width} ({a.frames} frames of {', '.join(HISTORY_TERMS)})")


if __name__ == "__main__":
    main()
