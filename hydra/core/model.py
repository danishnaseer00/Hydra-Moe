from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 50304
    real_vocab: int = 50262  # padded rows above this are never valid tokens
    seq: int = 1024
    d: int = 768
    layers: int = 12
    heads: int = 12
    experts: int = 8
    top_k: int = 2
    d_ff: int = 1024
    cap: float = 1.25
    aux_coef: float = 0.01


def rope(x, cos, sin):
    a, b = x.float().chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1).type_as(x)


class Attn(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.h = c.heads
        s.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        s.o = nn.Linear(c.d, c.d, bias=False)

    def forward(s, x, cos, sin, mask=None, kv=None):
        B, T, C = x.shape
        q, k, v = s.qkv(x).view(B, T, 3, s.h, C // s.h).permute(2, 0, 3, 1, 4)
        if cos.dim() == 3:  # per-sequence positions (B, [1,] T, hd/2)
            cos, sin = cos[:, None], sin[:, None]
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        if kv is not None:
            if kv[0] is not None:
                k, v = torch.cat([kv[0], k], 2), torch.cat([kv[1], v], 2)
            kv[0], kv[1] = k, v
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return s.o(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):  # SwiGLU
    def __init__(s, d, f):
        super().__init__()
        s.up = nn.Linear(d, 2 * f, bias=False)
        s.down = nn.Linear(f, d, bias=False)

    def forward(s, x):
        a, b = s.up(x).chunk(2, -1)
        return s.down(F.silu(a) * b)


class MoE(nn.Module):
    """1 shared expert + top-k of N routed experts, Switch-style load-balancing loss.

    Tokens are sorted by expert into a fixed-capacity grid so the experts run as one
    batched GEMM. Overflow past `cap` is dropped (GShard-style), which keeps shapes
    static and removes the host sync the per-expert loop needed.
    """

    def __init__(s, c):
        super().__init__()
        s.k, s.n, s.cap = c.top_k, c.experts, c.cap
        s.router = nn.Linear(c.d, c.experts, bias=False)
        s.shared = MLP(c.d, c.d_ff)
        s.up = nn.Parameter(torch.empty(c.experts, c.d, 2 * c.d_ff))
        s.down = nn.Parameter(torch.empty(c.experts, c.d_ff, c.d))

    def forward(s, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        probs = s.router(x).float().softmax(-1)
        w, idx = probs.topk(s.k, -1)
        w = (w / w.sum(-1, keepdim=True)).to(x.dtype)
        if not s.training:  # exact routing (inference / RL): pad each expert to max load, no dropping
            ids, order = idx.flatten().sort()
            counts = ids.bincount(minlength=s.n)
            pos = torch.arange(ids.numel(), device=ids.device) - (counts.cumsum(0) - counts)[ids]
            cap = int(counts.max())
            slot = ids * cap + pos
            grid = torch.zeros((s.n * cap, x.shape[1]), dtype=x.dtype, device=x.device)
            grid = grid.index_copy(0, slot, x[order // s.k])
            a, b = torch.bmm(grid.view(s.n, cap, -1), s.up).chunk(2, -1)
            out = torch.bmm(F.silu(a) * b, s.down).view(s.n * cap, -1)
            y = torch.zeros_like(x).index_add(0, order // s.k, out[slot] * w.reshape(-1)[order][:, None])
            aux = s.n * (counts / counts.sum() * probs.mean(0)).sum()
            return (s.shared(x) + y).view(shape), aux, counts
        ids, order = idx.flatten().sort()
        counts = ids.bincount(minlength=s.n)
        rank = torch.arange(ids.numel(), device=x.device) - (counts.cumsum(0) - counts)[ids]
        cap = int(s.cap * ids.numel() / s.n)
        cell = torch.full((s.n * (cap + 1),), ids.numel(), device=x.device)  # last column = trash
        cell.scatter_(0, ids * (cap + 1) + rank.clamp(max=cap), order)
        grid = cell.view(s.n, cap + 1)
        src = x[(grid // s.k).clamp(max=x.shape[0] - 1)]
        a, b = torch.bmm(src, s.up).chunk(2, -1)
        y = torch.bmm(F.silu(a) * b, s.down)[:, :cap].reshape(-1, shape[-1])
        out = torch.zeros(ids.numel() + 1, shape[-1], dtype=y.dtype, device=y.device)
        out = out.index_copy(0, grid[:, :cap].reshape(-1), y)
        aux = s.n * (counts / counts.sum() * probs.mean(0)).sum()
        y2 = (out[: ids.numel()].view(-1, s.k, shape[-1]) * w[..., None]).sum(1)
        return (s.shared(x) + y2).view(shape), aux, counts


class Block(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.n1, s.n2 = nn.RMSNorm(c.d), nn.RMSNorm(c.d)
        s.attn, s.moe = Attn(c), MoE(c)

    def forward(s, x, cos, sin, mask=None, kv=None):
        x = x + s.attn(s.n1(x), cos, sin, mask, kv)
        y, aux, load = s.moe(s.n2(x))
        return x + y, aux, load


class Hydra(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c = c
        s.emb = nn.Embedding(c.vocab, c.d)
        s.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        s.norm = nn.RMSNorm(c.d)
        hd = c.d // c.heads
        t = torch.outer(torch.arange(c.seq).float(), 1 / 10000 ** (torch.arange(0, hd, 2) / hd))
        s.register_buffer("cos", t.cos(), persistent=False)
        s.register_buffer("sin", t.sin(), persistent=False)
        for p in s.parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.02)

    def forward(s, idx, pos=None, mask=None, cache=None):
        T = idx.size(1)
        cos, sin = (s.cos[:T], s.sin[:T]) if pos is None else (s.cos[pos], s.sin[pos])
        x, aux, loads = s.emb(idx), 0, []
        for i, b in enumerate(s.blocks):
            x, a, load = b(x, cos, sin, mask, None if cache is None else cache[i])
            aux, loads = aux + a, loads + [load]
        return s.norm(x) @ s.emb.weight.T, aux / len(s.blocks), torch.stack(loads)

    @torch.no_grad()
    def generate(s, idx, n, temp=1.0):  # ponytail: no KV cache, add before RL rollouts
        was_training = s.training
        s.eval()  # exact MoE routing (no capacity drop)
        try:
            for _ in range(n):
                logits, _, _ = Hydra.forward(s, idx[:, -s.c.seq:])  # bypass compiled __call__: T grows every token
                z = logits[:, -1].float()
                z[..., s.c.real_vocab:] = -float("inf")  # unused padded vocab rows
                idx = torch.cat([idx, torch.multinomial((z / temp).softmax(-1), 1)], 1)
        finally:
            s.train(was_training)
        return idx

    @torch.no_grad()
    def generate_batch(s, prompts, n, temp=1.0, top_p=1.0, stop=None, return_logp=False):
        """Left-padded batched decoding with KV cache. prompts: list[list[int]] -> completions (and optional logps)."""
        was_training = s.training
        s.eval()
        try:
            dev = next(s.parameters()).device
            B, lens = len(prompts), [len(p) for p in prompts]
            T = max(lens)
            idx = torch.zeros((B, T), dtype=torch.long, device=dev)
            pos = torch.zeros((B, T), dtype=torch.long, device=dev)
            valid = torch.zeros((B, T), dtype=torch.bool, device=dev)
            for b, p in enumerate(prompts):
                L = len(p)
                idx[b, T - L:] = torch.tensor(p, dtype=torch.long, device=dev)
                pos[b, T - L:] = torch.arange(L, device=dev)
                valid[b, T - L:] = True
            eye = torch.eye(T, dtype=torch.bool, device=dev)
            causal = torch.ones((T, T), dtype=torch.bool, device=dev).tril()
            mask = ((causal[None] & valid[:, None, :]) | eye[None])[:, None]
            cache = [[None, None] for _ in range(s.c.layers)]
            logits, _, _ = Hydra.forward(s, idx, pos=pos, mask=mask, cache=cache)
            next_pos = torch.tensor(lens, dtype=torch.long, device=dev)
            done = torch.zeros(B, dtype=torch.bool, device=dev)
            toks, lps = [], []
            for _ in range(n):
                z = logits[:, -1].float()
                z[..., s.c.real_vocab:] = -float("inf")
                if temp <= 0:
                    nxt = z.argmax(-1, keepdim=True)
                else:
                    z = z / temp
                    if top_p < 1.0:
                        srt, si = z.sort(-1, descending=True)
                        p = srt.softmax(-1)
                        keep = (p.cumsum(-1) - p) < top_p
                        z = torch.full_like(z, -float("inf")).scatter(
                            1, si, torch.where(keep, srt, torch.full_like(srt, -float("inf"))))
                    lp = z.log_softmax(-1)
                    nxt = lp.exp().multinomial(1)
                if return_logp:
                    tok_lp = (z.log_softmax(-1) if temp <= 0 else lp).gather(1, nxt)
                    if stop is not None:
                        tok_lp = tok_lp.masked_fill(done[:, None], 0.0)
                    lps.append(tok_lp[:, 0])
                if stop is not None:
                    nxt = nxt.masked_fill(done[:, None], stop)
                    done = done | (nxt[:, 0] == stop)
                toks.append(nxt[:, 0])
                if stop is not None and bool(done.all()):
                    break
                valid = torch.cat([valid, torch.ones((B, 1), dtype=torch.bool, device=dev)], 1)
                logits, _, _ = Hydra.forward(s, nxt, pos=next_pos[:, None],
                                             mask=valid[:, None, None, :], cache=cache)
                next_pos = next_pos + 1
        finally:
            s.train(was_training)
        out = torch.stack(toks, 1).tolist()
        if return_logp:
            return out, torch.stack(lps, 1).tolist()
        return out
