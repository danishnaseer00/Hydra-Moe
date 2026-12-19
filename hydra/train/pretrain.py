import math
import os
import time
from dataclasses import asdict
import numpy as np
import torch
import torch.nn.functional as F
from hydra.core.model import Hydra
from hydra.core.data import enc, EOT


def get_batch(path, B, T):
    d = np.memmap(path, dtype=np.uint16, mode="r")
    i = np.random.randint(0, len(d) - T - 1, B)
    x = torch.from_numpy(np.stack([d[j : j + T + 1] for j in i]).astype(np.int64)).cuda(non_blocking=True)
    return x[:, :-1], x[:, 1:]


def lm_loss(logits, y, chunk=8192):
    """Chunked cross-entropy in fp32: same loss, ~11 GB less peak than casting all logits."""
    f, t = logits.reshape(-1, logits.size(-1)), y.reshape(-1)
    return sum(F.cross_entropy(a.float(), b, reduction="sum") for a, b in zip(f.split(chunk), t.split(chunk))) / t.numel()


def train(data, ckpt, cfg, tokens, B=32, accum=16, lr=6e-4, eval_every=250, commit=None):
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = Hydra(cfg).cuda()
    total = sum(p.numel() for p in model.parameters())
    per_expert = (model.blocks[0].moe.up.numel() + model.blocks[0].moe.down.numel()) // cfg.experts
    idle = (cfg.experts - cfg.top_k) * per_expert * cfg.layers
    print(f"params: {total / 1e6:.0f}M total, {(total - idle) / 1e6:.0f}M active")

    params = list(model.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=True,
    )
    steps, step = tokens // (B * accum * cfg.seq), 0
    if os.path.exists(ckpt):
        s = torch.load(ckpt)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step = s["step"]
        print(f"resumed at step {step}")
    warm = max(steps // 100, 10)
    model.compile()

    def loss_on(split):
        x, y = get_batch(f"{data}/{split}.bin", B, cfg.seq)
        with torch.autocast("cuda", torch.bfloat16):
            logits, aux, load = model(x)
        return lm_loss(logits, y), aux, load

    while step < steps:
        lr_t = lr * min(1, (step + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr_t
        t0 = time.time()
        for _ in range(accum):
            loss, aux, load = loss_on("train")
            ((loss + cfg.aux_coef * aux) / accum).backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % 10 == 0:
            load = load.float()
            imb = (load.max(1).values / load.mean(1)).mean()  # 1.0 = perfectly balanced experts
            print(f"step {step}/{steps} loss {loss.item():.3f} aux {aux.item():.3f} imb {imb:.2f} "
                  f"lr {lr_t:.1e} norm {norm:.2f} tok/s {B * accum * cfg.seq / (time.time() - t0):,.0f}", flush=True)

        if step % eval_every == 0 or step == steps:
            with torch.no_grad():
                val = sum(loss_on("val")[0].item() for _ in range(20)) / 20
            os.makedirs(os.path.dirname(ckpt), exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": asdict(cfg)}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
            if commit:
                commit()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                try:
                    sample = enc.decode(model.generate(torch.tensor([[EOT]], device="cuda"), 64)[0, 1:].tolist())
                except Exception as e:
                    sample = f"FAILED {type(e).__name__}: {e}"
            print(f"--- step {step} val {val:.3f} | {sample!r}", flush=True)
