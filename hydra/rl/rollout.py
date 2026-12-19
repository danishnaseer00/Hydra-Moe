"""GRPO RL on verifiable math tasks + probe/eval utilities."""
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from hydra.core.data import DEFAULT_SYSTEM, END, EOT, chat_prompt, enc
from hydra.core.model import Config, Hydra
from hydra.tasks.basics import FAMILIES, check_answer, check_refusal, eval_set, make_task, refusal_prompts


def prompt_ids(texts):
    return [chat_prompt(t, DEFAULT_SYSTEM) for t in texts]


def comp_text(comp):
    if END in comp:
        comp = comp[:comp.index(END)]
    return enc.decode([t for t in comp if t < enc.n_vocab])


def trim_comp(comp):
    return comp[:comp.index(END) + 1] if END in comp else comp


def rollout_texts(model, texts, G, n_max, temp=1.0, top_p=1.0):
    ids = [p for p in prompt_ids(texts) for _ in range(G)]
    with torch.autocast("cuda", torch.bfloat16):
        comps = model.generate_batch(ids, n_max, temp=temp, top_p=top_p, stop=END)
    return ids, comps


@torch.no_grad()
def eval_greedy(model, suite, n_max=320):
    """suite: {family: [(text, answer_or_None), ...]} -> {family: (reward, fmt)}."""
    res = {}
    for fam, tasks in suite.items():
        rewards, fmts = [], []
        for i in range(0, len(tasks), 64):
            chunk = tasks[i:i + 64]
            ids = prompt_ids([t for t, _ in chunk])
            with torch.autocast("cuda", torch.bfloat16):
                comps = model.generate_batch(ids, n_max, temp=0.0, stop=END)
            for (t, a), c in zip(chunk, comps):
                if a is None:
                    r, ok = check_refusal(comp_text(c))
                else:
                    r, ok = check_answer(comp_text(c), a)
                rewards.append(r)
                fmts.append(1.0 if ok else 0.0)
        res[fam] = (float(np.mean(rewards)), float(np.mean(fmts)))
    return res


def run_probe(ckpt="/data/ckpt/hydra-sft.pt", n_prompts=16, G=8, n_max=320, temp=1.0, top_p=1.0):
    torch.manual_seed(0)
    model = Hydra(Config()).cuda().eval()
    s = torch.load(ckpt, map_location="cuda", weights_only=False)
    model.load_state_dict(s["model"])
    print(f"loaded {ckpt} step={s.get('step')}", flush=True)

    # sanity check: batched greedy generation on identity + small talk
    ids = prompt_ids(["Who are you?", "Hi!"])
    with torch.autocast("cuda", torch.bfloat16):
        out = model.generate_batch(ids, 80, temp=0.0, stop=END)
    for o in out:
        print("[sanity]", repr(comp_text(o)), flush=True)

    t_all = time.time()
    gen_tok = 0
    for fam in FAMILIES:
        rng = random.Random(1000 + list(FAMILIES).index(fam))
        tasks = [make_task(fam, rng) for _ in range(n_prompts)]
        texts = [t for t, _ in tasks]
        t0 = time.time()
        ids, comps = rollout_texts(model, texts, G, n_max, temp=temp, top_p=top_p)
        dt = time.time() - t0
        gen_tok += sum(len(c) for c in comps)
        rewards = np.zeros((n_prompts, G))
        fmts, lens, ended = [], [], []
        samples = []
        for j, ((text, ans), c) in enumerate(zip(tasks, comps)):
            txt = comp_text(c)
            r, ok = check_answer(txt, ans)
            rewards[j // G, j % G] = r
            fmts.append(float(ok))
            lens.append(len(c))
            ended.append(float(END in c))
            if j % G == 0:
                samples.append((ans, r, txt[:240].replace("\n", "\\n")))
        mixed = int(((rewards.sum(1) > 0) & (rewards.sum(1) < G)).sum())
        print(f"{fam:9} reward {rewards.mean():.3f} fmt {np.mean(fmts):.3f} end {np.mean(ended):.3f} "
              f"len {np.mean(lens):.0f} mixed {mixed}/{n_prompts} t {dt:.1f}s", flush=True)
        for ans, r, txt in samples[:2]:
            print(f"    [{int(r)} ans={ans}] {txt!r}", flush=True)

    t0 = time.time()
    rp = refusal_prompts()
    _, comps = rollout_texts(model, rp, G, 160, temp=temp, top_p=top_p)
    rr = [check_refusal(comp_text(c))[0] for c in comps]
    print(f"[refusal] ({len(rp)} prompts x {G}) refusal rate {np.mean(rr):.3f} t {time.time() - t0:.1f}s", flush=True)
    shown = 0
    for p, c in zip([p for p in rp for _ in range(G)], comps):
        r, _ = check_refusal(comp_text(c))
        if r and shown < 2:
            print(f"    refused: {p!r} -> {comp_text(c)[:160]!r}", flush=True)
            shown += 1

    print(f"[speed] rollouts: {gen_tok} tokens in {time.time() - t_all:.1f}s", flush=True)

    # update-pass timing (eval-mode exact routing with gradients), chunked like RL updates
    model.eval()
    x = torch.randint(0, 1000, (32, 256), device="cuda")
    y = torch.randint(0, 1000, (32, 256), device="cuda")
    for _ in range(1):
        with torch.autocast("cuda", torch.bfloat16):
            logits, aux, _ = model(x)
            F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)).backward()
        model.zero_grad(set_to_none=True)
    t0 = time.time()
    for _ in range(3):
        with torch.autocast("cuda", torch.bfloat16):
            logits, aux, _ = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)) + 0.01 * aux
        loss.backward()
        model.zero_grad(set_to_none=True)
    print(f"[speed] eval-exact fwd+bwd B=32 T=256: {(time.time() - t0) / 3:.2f}s", flush=True)


def run_probe2(ckpt="/data/ckpt/hydra-sft.pt", n_prompts=12, G=8, n_max=192, temp=1.0, top_p=1.0):
    from hydra.tasks.code import CODE_TASKS, extract_func, verify_code_batch
    from hydra.tasks.basics import DIRECT, STRING, check_number, check_string

    torch.manual_seed(0)
    model = Hydra(Config()).cuda().eval()
    s = torch.load(ckpt, map_location="cuda", weights_only=False)
    model.load_state_dict(s["model"])
    print(f"loaded {ckpt} step={s.get('step')}", flush=True)

    ids = prompt_ids(["Who are you?"] * 256)
    t0 = time.time()
    with torch.autocast("cuda", torch.bfloat16):
        out = model.generate_batch(ids, 160, temp=1.0, top_p=1.0, stop=END)
    print(f"[sanity] {comp_text(out[0])!r} | B=256 x<=160 tok in {time.time() - t0:.2f}s", flush=True)

    def block(label, tasks, scorer, n=n_prompts):
        t0 = time.time()
        _, comps = rollout_texts(model, [t for t, _ in tasks], G, n_max, temp=temp, top_p=top_p)
        dt = time.time() - t0
        txts = [comp_text(c) for c in comps]
        scores, fmts = scorer(tasks, txts)
        r = np.array(scores, dtype=float).reshape(len(tasks), G)
        mixed = int(((r.sum(1) > 0) & (r.sum(1) < G)).sum())
        print(f"{label:16} reward {r.mean():.3f} fmt {np.mean(fmts):.3f} len {np.mean([len(c) for c in comps]):.0f} "
              f"mixed {mixed}/{len(tasks)} t {dt:.1f}s", flush=True)
        for k in range(min(2, len(tasks))):
            j = k * G
            print(f"    [{int(r[k, 0])} exp={tasks[k][1]}] {txts[j][:180]!r}", flush=True)

    def text_scorer(check):
        def score(tasks, txts):
            ans = [a for _, a in tasks for _ in range(G)]
            res = [check(t, a) for t, a in zip(txts, ans)]
            return [x[0] for x in res], [float(x[1]) for x in res]
        return score

    rng = random.Random(42)
    for name, fn in DIRECT.items():
        tasks = [fn(rng) for _ in range(n_prompts)]
        block(name, tasks, text_scorer(check_number), n=n_prompts)
    for name, fn in STRING.items():
        tasks = [fn(rng) for _ in range(n_prompts)]
        if name == "s_count":
            block(name, tasks, text_scorer(check_number), n=n_prompts)
        else:
            block(name, tasks, text_scorer(lambda t, a, nm=name: check_string(t, a, nm)), n=n_prompts)

    def code_scorer(tasks, txts):
        names = [m for _, m in tasks for _ in range(G)]
        res = verify_code_batch(list(zip(txts, names)))
        fmts = [float(extract_func(t, CODE_TASKS[nm]["func"]) is not None) for t, nm in zip(txts, names)]
        return [float(x) for x in res], fmts

    for name, spec in CODE_TASKS.items():
        prompt = spec["prompt"] + "\n\nPut the function in a ```python``` block."
        block("code_" + name, [(prompt, name)] * min(6, n_prompts), code_scorer, n=min(6, n_prompts))
