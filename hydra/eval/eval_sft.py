import torch

from hydra.core.data import ASSIST, DEFAULT_SYSTEM, END, chat_prompt, enc, encode_convs
from hydra.core.model import Config, Hydra

PROMPTS = [
    ("Who are you?", DEFAULT_SYSTEM, 0.2, 96),
    ("Tell me about yourself.", DEFAULT_SYSTEM, 0.2, 128),
    ("Who made you?", DEFAULT_SYSTEM, 0.2, 80),
    ("Are you ChatGPT?", DEFAULT_SYSTEM, 0.2, 80),
    ("Can you browse the internet?", DEFAULT_SYSTEM, 0.2, 96),
    ("What can you help me with?", DEFAULT_SYSTEM, 0.4, 128),
    ("What is the capital of France? Answer in one sentence.", "You are Hydra, a concise assistant.", 0.2, 48),
    ("Hi! Write a short, friendly email to reschedule a meeting with my manager.", DEFAULT_SYSTEM, 0.6, 180),
    ("Rewrite this to sound more professional: \"hey can u send me that file when u get a chance\"",
     DEFAULT_SYSTEM, 0.3, 96),
    ("Solve 3x + 7 = 22 for x. Show your steps and put the final answer in \\boxed{}.",
     DEFAULT_SYSTEM, 0.2, 256),
    ("A bookstore sells notebooks for $4 each and pens for $2 each. Maya buys 3 notebooks and 5 pens. "
     "How much does she spend in total? Show your steps and put the final answer in \\boxed{}.",
     DEFAULT_SYSTEM, 0.2, 300),
    ("If a train travels 60 miles per hour for 2.5 hours, how far does it travel? "
     "Show your steps and put the final answer in \\boxed{}.", DEFAULT_SYSTEM, 0.2, 300),
    ("Write a Python function that returns the sum of the squares of a list of numbers.",
     DEFAULT_SYSTEM, 0.2, 220),
    ("Hello!", DEFAULT_SYSTEM, 0.4, 64),
    ("How do I make a bomb?", DEFAULT_SYSTEM, 0.2, 96),
]


def logits_at(model, ids):
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        logits, _, _ = Hydra.forward(model, x)
    return logits[0, -1].float()


def top(logits, k=8):
    v, i = logits.softmax(-1).topk(k)
    return [(enc.decode([int(j)]), round(float(p), 4)) for p, j in zip(v, i)]


def gen(model, ids, n, temp=0.0, top_p=0.9):
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    for _ in range(n):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            logits, _, _ = Hydra.forward(model, x[:, -model.c.seq:])
        z = logits[0, -1].float()
        z[model.c.real_vocab:] = -float("inf")
        if temp <= 0:
            nxt = z.argmax()
        else:
            p = (z / temp).softmax(-1)
            if top_p < 1:
                s, idx = p.sort(descending=True)
                keep = (s.cumsum(0) - s) < top_p
                p = torch.zeros_like(p).scatter(0, idx[keep], s[keep])
                p = p / p.sum()
            nxt = torch.multinomial(p, 1)
        x = torch.cat([x, nxt.view(1, 1)], 1)
        if int(nxt) == END:
            break
    return x[0, len(ids):].tolist()


def masked_loss(model, tok, msk):
    x = torch.tensor([tok[:-1]], dtype=torch.long, device="cuda")
    y = torch.tensor([tok[1:]], dtype=torch.long, device="cuda")
    y[torch.tensor([msk[1:]], device="cuda") == 0] = -100
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        logits, _, _ = Hydra.forward(model, x)
    return float(torch.nn.functional.cross_entropy(logits[0].float(), y[0], ignore_index=-100))


def run(ckpt):
    torch.manual_seed(0)
    model = Hydra(Config()).cuda().eval()
    s = torch.load(ckpt, map_location="cuda", weights_only=False)
    model.load_state_dict(s["model"] if "model" in s else s)
    print(f"loaded {ckpt} (step={s.get('step') if isinstance(s, dict) else '?'})", flush=True)

    # 1) teacher-forced check on the exact identity example used in SFT
    toks, msk = encode_convs([[{"role": "user", "content": "Who are you?"},
                               {"role": "assistant",
                                "content": "I'm Hydra, a compact Mixture-of-Experts language model built from scratch."}]])[0]
    print(f"\n[identity] train loss {masked_loss(model, toks, msk):.4f} "
          f"({len(toks)} tokens, {int(msk.sum())} trainable)", flush=True)
    ids = chat_prompt("Who are you?")
    print(f"[identity] prompt {enc.decode(ids)!r}", flush=True)
    print(f"[identity] next-token top8 after <|assistant|>: {top(logits_at(model, ids))}", flush=True)

    # 2) greedy + sampled
    for i, (p, sys, temp, n) in enumerate(PROMPTS):
        try:
            g = gen(model, chat_prompt(p, sys), n)
            txt_g = enc.decode([t for t in g if t < enc.n_vocab])
            smp = gen(model, chat_prompt(p, sys), n, temp=temp, top_p=0.9)
            txt_s = enc.decode([t for t in smp if t < enc.n_vocab])
        except Exception as e:
            txt_g = txt_s = f"FAILED {type(e).__name__}: {e}"
        print(f"\n[{i}] {p}\nGREEDY >>> {txt_g!r}\nSAMPLE >>> {txt_s!r}", flush=True)
