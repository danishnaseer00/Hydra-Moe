import re

import numpy as np
import torch
import torch.nn.functional as F

from hydra.core.data import ASSIST, enc, encode_convs
from hydra.core.model import Config, Hydra


@torch.no_grad()
def bucket_ce(model, tok_path, msk_path, n=48, seq=1024, B=8, seed=0):
    """Split next-token CE into (first token after <|assistant|>) vs (continuation tokens)."""
    tok = np.memmap(tok_path, dtype=np.uint16, mode="r")
    msk = np.memmap(msk_path, dtype=np.uint8, mode="r")
    n_win = (len(tok) - 1) // seq
    rng = np.random.default_rng(seed)
    idxs = rng.choice(n_win, n, replace=False)
    first = rest = 0.0
    n_first = n_rest = 0
    for b in range(0, n, B):
        offs = idxs[b:b + B] * seq
        x = np.stack([tok[o:o + seq] for o in offs]).astype(np.int64)
        y = np.stack([tok[o + 1:o + seq + 1] for o in offs]).astype(np.int64)
        m = np.stack([msk[o + 1:o + seq + 1] for o in offs]).astype(bool)
        prev_assist = x == ASSIST
        x_t, y_t = torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()
        with torch.autocast("cuda", torch.bfloat16):
            logits, _, _ = Hydra.forward(model, x_t)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y_t.reshape(-1),
                             reduction="none").view_as(y_t).cpu().numpy()
        fm, rm = m & prev_assist, m & ~prev_assist
        first += ce[fm].sum()
        n_first += int(fm.sum())
        rest += ce[rm].sum()
        n_rest += int(rm.sum())
    return first / max(n_first, 1), n_first, rest / max(n_rest, 1), n_rest


def run(ckpt):
    torch.manual_seed(0)
    model = Hydra(Config()).cuda().eval()
    s = torch.load(ckpt, map_location="cuda", weights_only=False)
    model.load_state_dict(s["model"])
    print(f"loaded {ckpt} step={s.get('step')}", flush=True)

    for name in ("train", "val"):
        a, na, b, nb = bucket_ce(model, f"/data/sft/{name}.bin", f"/data/sft/{name}_mask.bin")
        print(f"[{name}] first-assistant-token CE {a:.3f} (n={na:,}) | other masked CE {b:.3f} (n={nb:,}) | "
              f"share of masked tokens that are first: {na / (na + nb):.1%}", flush=True)

    # per-token CE on the exact identity example
    toks, msk = encode_convs([[{"role": "user", "content": "Who are you?"},
                               {"role": "assistant",
                                "content": "I'm Hydra, a compact Mixture-of-Experts language model built from scratch."}]])[0]
    x = torch.tensor(toks[:-1].astype(np.int64))[None].cuda()
    y = torch.tensor(toks[1:].astype(np.int64))[None].cuda()
    with torch.autocast("cuda", torch.bfloat16):
        logits, _, _ = Hydra.forward(model, x)
    ce = F.cross_entropy(logits[0].float(), y[0], reduction="none").detach().cpu().numpy()
    print("\n[identity] per-target CE (target | mask | ce):", flush=True)
    for j in range(1, len(toks)):
        if msk[j]:
            print(f"  {enc.decode([int(toks[j])])!r:14} ce={ce[j - 1]:.2f}", flush=True)

    # where does identity data live inside train.bin?
    tok = np.memmap("/data/sft/train.bin", dtype=np.uint16, mode="r")
    raw = np.asarray(tok[-2_000_000:]).tobytes()
    q = np.array(enc.encode_ordinary("Who are you?"), dtype=np.uint16).tobytes()
    hits = [m.start() // 2 for m in re.finditer(re.escape(q), raw)]
    print(f"\n'Who are you?' occurrences in last 2M train tokens: {len(hits)}", flush=True)
    if hits:
        i = hits[0]
        w = np.frombuffer(raw, dtype=np.uint16)
        print(repr(enc.decode(w[max(0, i - 16):i + 30].tolist())), flush=True)
