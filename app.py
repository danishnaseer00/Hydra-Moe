import modal

app = modal.App("hydra")
vol = modal.Volume.from_name("hydra", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.9.1", "numpy", "tiktoken", "datasets")
    .add_local_python_source("hydra")
)


@app.function(image=image, volumes={"/data": vol}, cpu=16, memory=32768, timeout=8 * 3600)
def prep(name: str, tokens: int):
    from hydra.core.data import prep

    prep(f"/data/{name}", tokens)
    vol.commit()


@app.function(image=image, volumes={"/data": vol}, gpu="H100", timeout=24 * 3600)
def pretrain(smoke: bool = False):
    import os
    from hydra.core.model import Config
    from hydra.train.pretrain import train

    if not smoke:
        return train("/data/fwe", "/data/ckpt/hydra-base.pt", Config(), tokens=3_300_000_000, commit=vol.commit)
    ckpt = "/data/ckpt/smoke.pt"
    if os.path.exists(ckpt):
        os.remove(ckpt)
    train("/data/smoke", ckpt, Config(seq=256, d=128, layers=2, heads=4, d_ff=256),
          tokens=1_000_000, B=8, accum=2, eval_every=50)


@app.function(image=image, volumes={"/data": vol}, cpu=16, memory=32768, timeout=4 * 3600)
def prep_sft(chat_tokens: int = 420_000_000, math_tokens: int = 35_000_000, identity_tokens: int = 800_000):
    from hydra.core.data import prep_sft as run

    meta = run("/data/sft", chat_tokens=chat_tokens, math_tokens=math_tokens, identity_tokens=identity_tokens)
    vol.commit()
    return meta


@app.function(image=image, volumes={"/data": vol}, gpu="H100", timeout=12 * 3600)
def sft(epochs: float = 1.0, lr: float = 2e-4):
    from hydra.core.model import Config
    from hydra.train.sft import train_sft

    return train_sft("/data/sft", "/data/ckpt/hydra-base.pt", "/data/ckpt/hydra-sft.pt", Config(),
                     epochs=epochs, lr=lr, commit=vol.commit)


@app.function(image=image, volumes={"/data": vol}, gpu="H100", timeout=3600)
def sft_smoke():
    import os
    from hydra.core.model import Config
    from hydra.train.sft import train_sft

    ckpt = "/data/ckpt/sft-smoke.pt"
    if os.path.exists(ckpt):
        os.remove(ckpt)
    train_sft("/data/sft", "/data/ckpt/hydra-base.pt", ckpt, Config(),
              max_steps=6, eval_every=2, save_every=10, commit=vol.commit)


@app.function(image=image, volumes={"/data": vol}, gpu="L4", timeout=1800)
def eval_sft(ckpt: str = "/data/ckpt/hydra-sft.pt"):
    from hydra.eval.eval_sft import run

    run(ckpt)


@app.function(image=image, volumes={"/data": vol}, gpu="L4", timeout=1800)
def heldout_eval(ckpts: str = "/data/ckpt/hydra-sft.pt,/data/ckpt/hydra-rl.pt,/data/ckpt/hydra-rl2.pt,/data/ckpt/hydra-rl3.pt",
                 group: int = 8):
    from hydra.eval.heldout import run_heldout

    run_heldout([c.strip() for c in ckpts.split(",") if c.strip()], G=group)
    vol.commit()


@app.function(image=image, volumes={"/data": vol}, gpu="L4", timeout=1800)
def diag(ckpt: str = "/data/ckpt/hydra-sft.pt"):
    from hydra.eval.diag import run

    run(ckpt)


@app.function(image=image, volumes={"/data": vol}, gpu="H100", timeout=1800)
def probe_rl(ckpt: str = "/data/ckpt/hydra-sft.pt", n_prompts: int = 16, group: int = 8, n_max: int = 320):
    from hydra.rl.rollout import run_probe

    run_probe(ckpt, n_prompts=n_prompts, G=group, n_max=n_max)


@app.function(image=image, volumes={"/data": vol}, gpu="H100", timeout=1800)
def probe_rl2(ckpt: str = "/data/ckpt/hydra-sft.pt", n_prompts: int = 12, group: int = 8, n_max: int = 192):
    from hydra.rl.rollout import run_probe2

    run_probe2(ckpt, n_prompts=n_prompts, G=group, n_max=n_max)


@app.function(image=image, volumes={"/data": vol}, gpu="H100", timeout=8 * 3600)
def rl(steps: int = 150, lr: float = 2e-5, epochs: int = 2, n_code: int = 24, n_arith: int = 4,
       n_refuse: int = 4, n_string: int = 0, n_help: int = 0, n_cap: int = 0, group: int = 8, n_max: int = 192,
       kl: float = 0.04, temp: float = 1.0, eval_every: int = 30, save_every: int = 30,
       fresh: bool = False, base_ckpt: str = "/data/ckpt/hydra-sft.pt", ref_ckpt: str = "",
       ckpt: str = "/data/ckpt/hydra-rl.pt"):
    from hydra.rl.grpo import train_rl

    train_rl(base_ckpt, ckpt, steps=steps, n_code=n_code, n_arith=n_arith, n_refuse=n_refuse,
             n_string=n_string, n_help=n_help, n_cap=n_cap, G=group, n_max=n_max, temp=temp, epochs=epochs,
             lr=lr, kl_coef=kl, eval_every=eval_every, save_every=save_every, fresh=fresh,
             ref_ckpt=(ref_ckpt or None), commit=vol.commit)


@app.function(image=image, gpu="H100", timeout=1800)
def bench():
    import time
    import torch
    from hydra.core.model import Config, Hydra
    from hydra.train.pretrain import lm_loss

    def run(label, cap, mode=None):
        torch.cuda.reset_peak_memory_stats()
        cfg = Config(cap=cap)
        m = Hydra(cfg).cuda()
        m.compile() if mode is None else m.compile(mode=mode)
        opt = torch.optim.AdamW(m.parameters(), lr=6e-4, fused=True)
        x = torch.randint(0, cfg.vocab, (32, cfg.seq + 1), device="cuda")

        def step():
            with torch.autocast("cuda", torch.bfloat16):
                logits, aux, _ = m(x[:, :-1])
                loss = lm_loss(logits, x[:, 1:]) + cfg.aux_coef * aux
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            return loss.item()

        for _ in range(3):
            step()
        torch.cuda.synchronize()
        t0, n = time.time(), 10
        for _ in range(n):
            loss = step()
        dt = (time.time() - t0) / n
        tok = 32 * cfg.seq
        print(f"{label}: {dt * 1e3:.0f} ms/step | {tok / dt:,.0f} tok/s | "
              f"{4e9 / (tok / dt) / 3600:.1f} h for 4B | {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        del m, opt
        torch.cuda.empty_cache()

    for label, cap, mode in [
        ("cap 1.10 default", 1.10, None),
        ("cap 1.10 max-autotune", 1.10, "max-autotune-no-cudagraphs"),
        ("cap 1.10 reduce-overhead", 1.10, "reduce-overhead"),
    ]:
        try:
            run(label, cap, mode)
        except Exception as e:
            print(f"{label}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            torch.cuda.empty_cache()


@app.local_entrypoint()
def smoke():
    prep.remote("smoke", 5_000_000)
    pretrain.with_options(gpu="L4").remote(smoke=True)
