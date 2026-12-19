import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from hydra.core.data import DEFAULT_SYSTEM, END, EOT, SYS, USER, chat_prompt, enc
from hydra.core.model import Hydra


def masked_loss(logits, y, chunk=8192):
    """Chunked fp32 cross-entropy over non-(-100) targets, normalized by valid token count."""
    f, t = logits.reshape(-1, logits.size(-1)), y.reshape(-1)
    n = (t != -100).sum().clamp(min=1)
    s = sum(F.cross_entropy(a.float(), b, reduction="sum", ignore_index=-100)
            for a, b in zip(f.split(chunk), t.split(chunk)))
    return s / n


def sft_batch(idxs, tok, msk, seq, device="cuda"):
    """Gather windows i -> tokens [i*seq, i*seq+seq] (seq inputs + next-token targets; mask on targets)."""
    offs = np.asarray(idxs, dtype=np.int64) * seq
    x = torch.from_numpy(np.stack([tok[o:o + seq + 1] for o in offs]).astype(np.int64)).to(device, non_blocking=True)
    m = torch.from_numpy(np.stack([msk[o:o + seq + 1] for o in offs]).astype(np.int64)).to(device, non_blocking=True)
    y = x[:, 1:].clone()
    y[m[:, 1:] == 0] = -100
    return x[:, :-1], y


@torch.no_grad()
def reply(model, prompt, system=DEFAULT_SYSTEM, max_new=120, temp=0.7):
    ids = chat_prompt(prompt, system)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    with torch.autocast("cuda", torch.bfloat16):
        out = model.generate(x, max_new, temp=temp)
    gen = out[0, len(ids):].tolist()
    if END in gen:
        gen = gen[:gen.index(END)]
    return enc.decode([t for t in gen if 0 <= t < enc.n_vocab])


def train_sft(data, base_ckpt, ckpt, cfg, epochs=1.0, lr=2e-4, B=32, accum=4, eval_every=200,
              save_every=250, sample_every=500, max_steps=None, commit=None):
    seq = cfg.seq
    tok = np.memmap(f"{data}/train.bin", dtype=np.uint16, mode="r")
    msk = np.memmap(f"{data}/train_mask.bin", dtype=np.uint8, mode="r")
    vtok = np.memmap(f"{data}/val.bin", dtype=np.uint16, mode="r")
    vmsk = np.memmap(f"{data}/val_mask.bin", dtype=np.uint8, mode="r")
    assert len(tok) == len(msk) and (len(tok) - 1) % seq == 0
    assert len(vtok) == len(vmsk) and (len(vtok) - 1) % seq == 0
    n_train = (len(tok) - 1) // seq
    n_val = (len(vtok) - 1) // seq
    steps_per_epoch = n_train // (B * accum)
    steps = int(epochs * steps_per_epoch) if max_steps is None else max_steps
    assert steps > 0 and steps_per_epoch > 0 and n_val >= B
    print(f"data: {n_train:,} train windows ({len(tok) / 1e6:.1f}M tokens), {n_val:,} val windows | "
          f"{steps_per_epoch} steps/epoch, training {steps} steps", flush=True)

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = Hydra(cfg).cuda()
    total = sum(p.numel() for p in model.parameters())
    print(f"params: {total / 1e6:.0f}M total", flush=True)
    base = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(base["model"])
    del base
    # special chat tokens were never seen in pretraining: start them from the trained EOT embedding
    with torch.no_grad():
        e = model.emb.weight[EOT].clone()
        for t in range(USER, SYS + 1):
            model.emb.weight[t].copy_(e)

    step = 0
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        step = int(s.get("step", 0))
        print(f"resumed from {ckpt} at step {step}", flush=True)
        if step >= steps:
            print("checkpoint already at/past target steps", flush=True)
            return

    params = list(model.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=True,
    )
    warm = max(min(steps // 20, 200), 10)

    def lr_at(s):
        if s < warm:
            return lr * (s + 1) / warm
        p = (s - warm) / max(steps - warm, 1)
        return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * p)))

    vbatches = [np.arange(i, i + B) for i in range(0, (n_val // B) * B, B)]

    @torch.no_grad()
    def eval_val():
        tot, cnt = 0.0, 0
        for idxs in vbatches:
            x, y = sft_batch(idxs, vtok, vmsk, seq)
            with torch.autocast("cuda", torch.bfloat16):
                logits, _, _ = model(x)
            loss = masked_loss(logits, y)
            n = int((y != -100).sum())
            tot += float(loss) * n
            cnt += n
        return tot / max(cnt, 1)

    def save(s):
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"model": state, "step": s, "cfg": asdict(cfg), "lr": lr, "epochs": epochs}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    def sample(prompt, temp=0.3, max_new=100, system=DEFAULT_SYSTEM):
        try:
            print(f"--- sample [{prompt[:44]!r}]: {reply(model, prompt, system=system, max_new=max_new, temp=temp)!r}",
                  flush=True)
        except Exception as e:
            print(f"--- sample FAILED {type(e).__name__}: {e}", flush=True)

    model.compile()
    print("compiled", flush=True)
    epoch, perm = -1, None
    while step < steps:
        ep = step // steps_per_epoch
        if ep != epoch:
            epoch = ep
            perm = np.random.default_rng(1000 + epoch).permutation(n_train)
            print(f"--- epoch {epoch + 1} start at step {step} ({steps_per_epoch} steps)", flush=True)
        pos = (step % steps_per_epoch) * B * accum
        lr_t = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr_t
        t0 = time.time()
        ce_acc = torch.zeros((), device="cuda")
        aux_acc = torch.zeros((), device="cuda")
        for b in range(accum):
            idxs = perm[pos + b * B: pos + (b + 1) * B]
            x, y = sft_batch(idxs, tok, msk, seq)
            with torch.autocast("cuda", torch.bfloat16):
                logits, aux, _ = model(x)
                ce = masked_loss(logits, y)
            ((ce + cfg.aux_coef * aux) / accum).backward()
            ce_acc += ce.detach()
            aux_acc += aux.detach()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % 10 == 0 or step == 1:
            dt = time.time() - t0
            eta = (steps - step) * dt / 3600
            print(f"step {step}/{steps} ce {ce_acc.item() / accum:.3f} aux {aux_acc.item() / accum:.3f} "
                  f"lr {lr_t:.2e} norm {float(norm):.2f} tok/s {B * accum * seq / dt:,.0f} eta {eta:.2f}h",
                  flush=True)

        if step % eval_every == 0 or step == steps:
            t1 = time.time()
            val = eval_val()
            print(f"--- step {step} val {val:.4f} ({time.time() - t1:.1f}s)", flush=True)

        if step % save_every == 0 or step == steps:
            save(step)
            if commit:
                commit()
            if step % sample_every == 0 or step == steps:
                sample("Who are you?", temp=0.3, max_new=80)
                if step == steps:
                    sample("Hi! Can you help me write a short, friendly email to reschedule a meeting?",
                           temp=0.7, max_new=160)
                    sample("Solve 3x + 7 = 22 for x. Show your steps and put the final answer in \\boxed{}.",
                           temp=0.2, max_new=160)
                    sample("Who are you? Answer in one sentence.", system="You are Hydra. Answer concisely.",
                           temp=0.3, max_new=80)
