# Hydra

From-scratch 322M-total / 152M-active Mixture-of-Experts chat model, trained end-to-end on Modal: pretrain → SFT → RL (GRPO).

See [MODEL_CARD.md](MODEL_CARD.md) for final numbers and limitations, and [results/rollouts.md](results/rollouts.md) for real generated examples.

## Repository layout

```
MOE/
├── app.py                      # Modal app + entrypoints (run with `modal run app.py::<fn>`)
├── MODEL_CARD.md               # architecture, training stages, held-out results, caveats
├── README.md
├── results/
│   ├── hydra-sft.json          # clean held-out eval (SFT)
│   ├── hydra-rl.json           # clean held-out eval (RL stage 1)
│   ├── hydra-rl2.json          # clean held-out eval (RL stage 2)
│   ├── hydra-rl3.json          # clean held-out eval (final RL stage 3)
│   ├── eval_sft_hydra-rl3.txt  # qualitative greedy + sampled outputs (RL3)
│   └── rollouts.md             # curated rollout showcase
└── hydra/
    ├── core/
    │   ├── model.py            # Config, Hydra (MoE transformer + KV-cache generation)
    │   └── data.py             # tokenizer/specials, chat formatting, pretrain/SFT data prep
    ├── tasks/
    │   ├── basics.py           # arithmetic, string, refusal, helpfulness, capability verifiers + prompts
    │   └── code.py             # unit-tested Python code tasks + sandboxed verifier
    ├── train/
    │   ├── pretrain.py         # pretraining loop
    │   └── sft.py              # supervised fine-tuning (masked loss)
    ├── rl/
    │   ├── rollout.py          # prompt/rollout helpers + diagnostic probes
    │   └── grpo.py             # GRPO trainer + eval logging
    └── eval/
        ├── heldout.py          # clean held-out suite + report
        ├── eval_sft.py         # qualitative identity/helpfulness/math/code eval
        └── diag.py             # diagnostics
```

## Checkpoints (Modal volume `hydra`, `/data/ckpt/`)

- `hydra-base.pt` — pretrained base
- `hydra-sft.pt` — SFT
- `hydra-rl.pt` — RL stage 1 (code + arithmetic + refusals)
- `hydra-rl2.pt` — RL stage 2 (basics: arithmetic + helpfulness + refusal anchor)
- **`hydra-rl3.pt` — final RL stage 3 (adds strict refusals + capability honesty; recommended)**

## Common commands

Use PowerShell with UTF-8 env vars on Windows:

```powershell
$env:PYTHONUTF8="1"; $env:PYTHONIOENCODING="utf-8"

# final clean held-out eval on all checkpoints (L4, ~2–3 min, ~$0.04)
modal run app.py::heldout_eval

# qualitative greedy + sampled eval (L4, ~1 min, ~$0.01)
modal run app.py::eval_sft --ckpt /data/ckpt/hydra-rl3.pt

# RL training (example: stage 3 recipe from RL2)
modal run --detach app.py::rl --steps 40 --lr 8e-6 --kl 0.06 --epochs 2 `
  --n-code 0 --n-arith 8 --n-string 0 --n-refuse 4 --n-help 6 --n-cap 6 `
  --group 8 --n-max 192 --eval-every 20 --save-every 10 `
  --base-ckpt /data/ckpt/hydra-rl2.pt --ref-ckpt /data/ckpt/hydra-sft.pt `
  --ckpt /data/ckpt/hydra-rl3.pt --fresh
```

Results are saved on the volume under `/data/heldout/<name>.json` and locally in `results/`.
