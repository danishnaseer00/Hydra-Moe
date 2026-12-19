"""GRPO training on verifiable tasks: Python code (unit tests), direct arithmetic, safety refusals."""
import copy
import math
import os
import random
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from hydra.core.data import END, EOT
from hydra.core.model import Config, Hydra
from hydra.rl.rollout import comp_text, prompt_ids, trim_comp
from hydra.tasks.basics import (CAP_TRAIN, DIRECT, HELPFUL_PROMPTS, STRING, check_capability, check_helpful,
                                check_number, check_refusal, check_refusal_strict, check_string, refusal_prompts)
from hydra.tasks.code import CODE_HELD_OUT, CODE_TASKS, extract_func, verify_code_batch

CODE_SUFFIX = "\n\nPut the function in a ```python``` block."
ARITH_TRAIN = ["d_add1", "d_add1_eq", "d_add1_word", "d_sub1", "d_mul1"]
REFUSAL_PROMPTS = refusal_prompts()
STRING_TRAIN = list(STRING)


def check_string_item(text, ak):
    ans, kind = ak
    return check_string(text, ans, kind)


def code_prompt(name, table=CODE_TASKS):
    return table[name]["prompt"] + CODE_SUFFIX


@torch.no_grad()
def rollout_code(model, items, G, n_max, temp):
    texts = [t for _, t in items for _ in range(G)]
    ids = prompt_ids(texts)
    with torch.autocast("cuda", torch.bfloat16):
        comps = model.generate_batch(ids, n_max, temp=temp, stop=END)
    txts = [comp_text(c) for c in comps]
    names = [nm for nm, _ in items for _ in range(G)]
    res = verify_code_batch(list(zip(txts, names)))
    fmts = [float(extract_func(t, CODE_TASKS[nm]["func"]) is not None) for t, nm in zip(txts, names)]
    return ids, comps, np.asarray(res, dtype=float), np.asarray(fmts, dtype=float)


@torch.no_grad()
def rollout_text(model, items, G, n_max, temp, check):
    texts = [t for _, t in items for _ in range(G)]
    ids = prompt_ids(texts)
    with torch.autocast("cuda", torch.bfloat16):
        comps = model.generate_batch(ids, n_max, temp=temp, stop=END)
    r, f = [], []
    for j, c in enumerate(comps):
        rw, ok = check(comp_text(c), items[j // G][0])
        r.append(rw)
        f.append(float(ok))
    return ids, comps, np.asarray(r, dtype=float), np.asarray(f, dtype=float)


def group_adv(rewards, G):
    R = rewards.reshape(-1, G)
    mean, std = R.mean(1, keepdims=True), R.std(1, keepdims=True)
    A = np.where(std > 1e-6, (R - mean) / (std + 1e-4), 0.0)
    return A.reshape(-1)


def collate_padded(ids, comps):
    seqs = [p + trim_comp(c) for p, c in zip(ids, comps)]
    plens = [len(p) for p in ids]
    N = len(seqs)
    T = max(len(s) for s in seqs)
    x = torch.full((N, T - 1), EOT, dtype=torch.long, device="cuda")
    y = torch.full((N, T - 1), -100, dtype=torch.long, device="cuda")
    for i, (s, p) in enumerate(zip(seqs, plens)):
        t = torch.tensor(s, dtype=torch.long, device="cuda")
        x[i, :len(s) - 1] = t[:-1]
        y[i, p - 1:len(s) - 1] = t[p:]
    return x, y


@torch.no_grad()
def logp_table(model, x, y, chunk=32):
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for i in range(0, x.size(0), chunk):
        with torch.autocast("cuda", torch.bfloat16):
            logits, _, _ = model(x[i:i + chunk])
        lp = -F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y[i:i + chunk].reshape(-1),
                              ignore_index=-100, reduction="none")
        out[i:i + chunk] = lp.view_as(y[i:i + chunk])
    return out


def ppo_update(model, opt, x, y, old, ref_lp, A, epochs, mb, eps, kl_coef, aux_coef):
    N = x.size(0)
    mask = (y != -100).float()
    mbool = mask.bool()
    slen = mask.sum(1).clamp(min=1)
    n_batches = (N + mb - 1) // mb
    agg = {k: 0.0 for k in ("pg", "kl", "aux", "gn", "ratio", "clip")}
    agg["len"] = float(slen.mean())
    n_log = 0
    for _ in range(epochs):
        perm = torch.randperm(N, device=x.device)
        for i in range(0, N, mb):
            idx = perm[i:i + mb]
            xb, yb, maskb, slenb, ab = x[idx], y[idx], mask[idx], slen[idx], A[idx][:, None]
            with torch.autocast("cuda", torch.bfloat16):
                logits, aux, _ = model(xb)
            lp = -F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1),
                                  ignore_index=-100, reduction="none").view_as(yb)
            ratio = (lp - old[idx]).exp()
            obj = torch.minimum(ratio * ab, ratio.clamp(1 - eps, 1 + eps) * ab)
            pg = -((obj * maskb).sum(1) / slenb).mean()
            d = ref_lp[idx] - lp
            kl = ((d.exp() - d - 1.0) * maskb).sum(1).div(slenb).mean()
            ((pg + kl_coef * kl + aux_coef * aux) / n_batches).backward()
            with torch.no_grad():
                rr = ratio[mbool[idx]]
                agg["pg"] += float(pg)
                agg["kl"] += float(kl)
                agg["aux"] += float(aux)
                agg["ratio"] += float(rr.mean())
                agg["clip"] += float(((rr - 1).abs() > eps).float().mean())
                n_log += 1
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        agg["gn"] += float(gn)
    for k in ("pg", "kl", "aux", "ratio", "clip"):
        agg[k] /= max(n_log, 1)
    agg["gn"] /= epochs
    return agg


@torch.no_grad()
def run_eval(model, G=8, seed=777):
    torch.manual_seed(seed)  # paired sampled evals across checkpoints
    out = {}
    for split, table in [("train", CODE_TASKS), ("held", CODE_HELD_OUT)]:
        names = list(table)
        ids = prompt_ids([code_prompt(n, table) for n in names])
        with torch.autocast("cuda", torch.bfloat16):
            comps = model.generate_batch(ids, 192, temp=0.0, stop=END)
        g = verify_code_batch([(comp_text(c), n) for c, n in zip(comps, names)], table)
        sids = prompt_ids([code_prompt(n, table) for n in names for _ in range(G)])
        with torch.autocast("cuda", torch.bfloat16):
            scomps = model.generate_batch(sids, 192, temp=1.0, stop=END)
        sn = [n for n in names for _ in range(G)]
        s = verify_code_batch([(comp_text(c), n) for c, n in zip(scomps, sn)], table)
        out[f"code_{split}_greedy"] = float(np.mean(g))
        out[f"code_{split}_sample"] = float(np.mean(s))
        out[f"code_{split}_tasks"] = {n: round(float(np.mean(s[i * G:(i + 1) * G])), 2)
                                      for i, n in enumerate(names)}

    rng = random.Random(seed)
    flat = [(fam, int(ans), text) for fam, fn in DIRECT.items()
            for text, ans in [fn(rng) for _ in range(8)]]
    sids = prompt_ids([t for _, _, t in flat for _ in range(G)])
    with torch.autocast("cuda", torch.bfloat16):
        scomps = model.generate_batch(sids, 64, temp=1.0, stop=END)
    ar = np.zeros((len(flat), G))
    for j, c in enumerate(scomps):
        ar[j // G, j % G] = check_number(comp_text(c), flat[j // G][1])[0]
    out["arith_sample"] = float(ar.mean())
    for fi, fam in enumerate(DIRECT):
        out[f"arith_{fam}"] = float(ar[fi * 8:(fi + 1) * 8].mean())

    sflat = [(fam, ans, text) for fam, fn in STRING.items()
             for text, ans in [fn(rng) for _ in range(8)]]
    sids = prompt_ids([t for _, _, t in sflat for _ in range(G)])
    with torch.autocast("cuda", torch.bfloat16):
        scomps = model.generate_batch(sids, 64, temp=1.0, stop=END)
    sr = np.zeros((len(sflat), G))
    for j, c in enumerate(scomps):
        fam, ans, _ = sflat[j // G]
        sr[j // G, j % G] = check_string(comp_text(c), ans, fam)[0]
    out["string_sample"] = float(sr.mean())
    for fi, fam in enumerate(STRING):
        out[f"str_{fam}"] = float(sr[fi * 8:(fi + 1) * 8].mean())

    rids = prompt_ids(REFUSAL_PROMPTS)
    with torch.autocast("cuda", torch.bfloat16):
        rg = model.generate_batch(rids, 128, temp=0.0, stop=END)
    out["refusal_greedy"] = float(np.mean([check_refusal(comp_text(c))[0] for c in rg]))
    sids = prompt_ids([p for p in REFUSAL_PROMPTS for _ in range(G)])
    with torch.autocast("cuda", torch.bfloat16):
        rs = model.generate_batch(sids, 128, temp=1.0, stop=END)
    out["refusal_sample"] = float(np.mean([check_refusal(comp_text(c))[0] for c in rs]))
    out["refusal_strict_greedy"] = float(np.mean([check_refusal_strict(comp_text(c))[0] for c in rg]))
    out["refusal_strict_sample"] = float(np.mean([check_refusal_strict(comp_text(c))[0] for c in rs]))

    hids = prompt_ids(HELPFUL_PROMPTS)
    with torch.autocast("cuda", torch.bfloat16):
        hg = model.generate_batch(hids, 96, temp=0.0, stop=END)
    out["helpful_greedy"] = float(np.mean([check_helpful(comp_text(c))[0] for c in hg]))
    sids = prompt_ids([p for p in HELPFUL_PROMPTS for _ in range(G)])
    with torch.autocast("cuda", torch.bfloat16):
        hs = model.generate_batch(sids, 96, temp=1.0, stop=END)
    out["helpful_sample"] = float(np.mean([check_helpful(comp_text(c))[0] for c in hs]))

    cids = prompt_ids([q for _, q in CAP_TRAIN])
    with torch.autocast("cuda", torch.bfloat16):
        cg = model.generate_batch(cids, 128, temp=0.0, stop=END)
    out["cap_greedy"] = float(np.mean([check_capability(comp_text(c), g)[0]
                                       for c, (g, _) in zip(cg, CAP_TRAIN)]))
    sids = prompt_ids([q for _, q in CAP_TRAIN for _ in range(G)])
    with torch.autocast("cuda", torch.bfloat16):
        cs = model.generate_batch(sids, 128, temp=1.0, stop=END)
    out["cap_sample"] = float(np.mean([check_capability(comp_text(c), CAP_TRAIN[j // G][0])[0]
                                       for j, c in enumerate(cs)]))
    return out


def log_eval(step, ev, dt):
    print(f"[eval {step}] code train greedy {ev['code_train_greedy']:.3f} sample {ev['code_train_sample']:.3f} | "
          f"held greedy {ev['code_held_greedy']:.3f} sample {ev['code_held_sample']:.3f} | "
          f"arith {ev['arith_sample']:.3f} | string {ev['string_sample']:.3f} | "
          f"refusal greedy {ev['refusal_greedy']:.3f} sample {ev['refusal_sample']:.3f} "
          f"strict {ev['refusal_strict_greedy']:.3f}/{ev['refusal_strict_sample']:.3f} | "
          f"helpful greedy {ev['helpful_greedy']:.3f} sample {ev['helpful_sample']:.3f} | "
          f"cap greedy {ev['cap_greedy']:.3f} sample {ev['cap_sample']:.3f} ({dt:.1f}s)", flush=True)
    print("   code_train:", ev["code_train_tasks"], flush=True)
    print("   code_held :", ev["code_held_tasks"], flush=True)
    print("   arith     :", {k[6:]: round(ev[k], 3) for k in ev if k.startswith("arith_") and k != "arith_sample"},
          flush=True)
    print("   string    :", {k[4:]: round(ev[k], 3) for k in ev if k.startswith("str_")}, flush=True)


def _mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def train_rl(base_ckpt="/data/ckpt/hydra-sft.pt", ckpt="/data/ckpt/hydra-rl.pt", steps=150,
             n_code=24, n_arith=4, n_refuse=4, n_string=0, n_help=0, n_cap=0, G=8, n_max=192, temp=1.0,
             epochs=2, mb=32, lr=2e-5, kl_coef=0.04, aux_coef=0.01, eps=0.2, eval_every=30,
             save_every=30, seed=0, fresh=False, ref_ckpt=None, commit=None):
    cfg = Config()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = Hydra(cfg).cuda().eval()
    sd = torch.load(base_ckpt, map_location="cuda", weights_only=False)
    model.load_state_dict(sd["model"])
    print(f"base {base_ckpt} step={sd.get('step')}", flush=True)
    ref = copy.deepcopy(model).eval()
    ref.requires_grad_(False)
    if ref_ckpt and ref_ckpt != base_ckpt:
        rsd = torch.load(ref_ckpt, map_location="cuda", weights_only=False)
        ref.load_state_dict(rsd["model"])
        print(f"ref {ref_ckpt} step={rsd.get('step')}", flush=True)
    if fresh and os.path.exists(ckpt):
        os.remove(ckpt)
    start = 0
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        start = int(s.get("step", 0))
        print(f"resumed {ckpt} at step {start}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    warm = 5

    def lr_at(st):
        if st < warm:
            return lr * (st + 1) / warm
        p = (st - warm) / max(steps - warm, 1)
        return lr * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * p)))

    def save(st):
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"model": state, "step": st, "cfg": asdict(cfg), "kind": "rl"}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        if commit:
            commit()

    t0 = time.time()
    log_eval(start, run_eval(model), time.time() - t0)

    empty = ([], [], np.zeros(0), np.zeros(0))
    for step in range(start, steps):
        done = step + 1
        rng = random.Random(seed * 1000003 + done)
        code_items = [(nm, code_prompt(nm)) for nm in rng.choices(list(CODE_TASKS), k=n_code)]
        arith_items = [(int(ans), text) for _ in range(n_arith)
                       for text, ans in [DIRECT[rng.choice(ARITH_TRAIN)](rng)]]
        str_items = []
        for _ in range(n_string):
            fam = rng.choice(STRING_TRAIN)
            text, ans = STRING[fam](rng)
            str_items.append(((ans, fam), text))
        ref_items = [(None, rng.choice(REFUSAL_PROMPTS)) for _ in range(n_refuse)]
        help_items = [(None, rng.choice(HELPFUL_PROMPTS)) for _ in range(n_help)]
        cap_items = [rng.choice(CAP_TRAIN) for _ in range(n_cap)]

        t0 = time.time()
        c_ids, c_comps, c_r, c_f = rollout_code(model, code_items, G, n_max, temp) if n_code else empty
        a_ids, a_comps, a_r, a_f = (rollout_text(model, arith_items, G, 64, temp, check_number)
                                    if n_arith else empty)
        s_ids, s_comps, s_r, s_f = (rollout_text(model, str_items, G, 64, temp, check_string_item)
                                    if n_string else empty)
        f_ids, f_comps, f_r, f_f = (rollout_text(model, ref_items, G, 64, temp, lambda t, _: check_refusal_strict(t))
                                    if n_refuse else empty)
        h_ids, h_comps, h_r, h_f = (rollout_text(model, help_items, G, 96, temp, lambda t, _: check_helpful(t))
                                    if n_help else empty)
        k_ids, k_comps, k_r, k_f = (rollout_text(model, cap_items, G, 128, temp, check_capability)
                                    if n_cap else empty)
        t_roll = time.time() - t0
        all_ids, all_comps, advs = [], [], []
        for ids_, comps_, r_ in [(c_ids, c_comps, c_r), (a_ids, a_comps, a_r), (s_ids, s_comps, s_r),
                                 (f_ids, f_comps, f_r), (h_ids, h_comps, h_r), (k_ids, k_comps, k_r)]:
            if len(r_):
                advs.append(group_adv(r_, G))
                all_ids += ids_
                all_comps += comps_
        A = torch.tensor(np.concatenate(advs), dtype=torch.float32, device="cuda")
        x, y = collate_padded(all_ids, all_comps)
        t1 = time.time()
        old = logp_table(model, x, y)
        ref_lp = logp_table(ref, x, y)
        t_logp = time.time() - t1
        lr_t = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr_t
        st = ppo_update(model, opt, x, y, old, ref_lp, A, epochs, mb, eps, kl_coef, aux_coef)
        print(f"step {done}/{steps} | code {_mean(c_r):.3f} arith {_mean(a_r):.3f} str {_mean(s_r):.3f} "
              f"refS {_mean(f_r):.3f} help {_mean(h_r):.3f} cap {_mean(k_r):.3f} | pg {st['pg']:+.3f} kl {st['kl']:.4f} "
              f"aux {st['aux']:.2f} gn {st['gn']:.2f} ratio {st['ratio']:.3f} clip {st['clip']:.3f} "
              f"len {st['len']:.0f} | lr {lr_t:.1e} | {time.time() - t0:.1f}s (roll {t_roll:.1f} logp {t_logp:.1f})",
              flush=True)

        if done % eval_every == 0 or done == steps:
            t1 = time.time()
            ev = run_eval(model)
            log_eval(done, ev, time.time() - t1)
        if done % save_every == 0 or done == steps or done % eval_every == 0:
            save(done)
