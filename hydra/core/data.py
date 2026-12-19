import glob
import json
import os
import time

import numpy as np
import tiktoken

_gpt2 = tiktoken.get_encoding("gpt2")
SPECIAL = ["<|user|>", "<|assistant|>", "<|tool|>", "<|end|>", "<|system|>"]  # reserved within 50304
enc = tiktoken.Encoding(
    "hydra",
    pat_str=_gpt2._pat_str,
    mergeable_ranks=_gpt2._mergeable_ranks,
    special_tokens={**_gpt2._special_tokens, **{t: 50257 + i for i, t in enumerate(SPECIAL)}},
)
EOT = enc.eot_token
USER, ASSIST, TOOL, END, SYS = range(50257, 50262)
ROLE = {"user": USER, "assistant": ASSIST, "tool": TOOL, "system": SYS}
DEFAULT_SYSTEM = "You are a helpful AI assistant named Hydra."
_ROLE_ALIASES = {
    "user": "user", "human": "user",
    "assistant": "assistant", "gpt": "assistant", "bot": "assistant",
    "system": "system",
    "tool": "tool", "function": "tool", "observation": "tool",
}


def prep(out, n_tokens):
    """Stream FineWeb-Edu, tokenize, write uint16 val.bin (first 1%, max 10M) + train.bin."""
    from datasets import load_dataset

    os.makedirs(out, exist_ok=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    val_n, n = min(n_tokens // 100, 10_000_000), 0
    with open(f"{out}/val.bin", "wb") as val, open(f"{out}/train.bin", "wb") as train:
        for batch in ds.iter(batch_size=8192):
            docs = enc.encode_ordinary_batch(batch["text"], num_threads=os.cpu_count())
            arr = np.concatenate([np.array([EOT, *d], dtype=np.uint16) for d in docs])
            cut = min(len(arr), max(0, val_n - n))
            val.write(arr[:cut].tobytes())
            train.write(arr[cut:].tobytes())
            n += len(arr)
            print(f"{n / 1e6:.0f}M tokens", flush=True)
            if n >= n_tokens:
                break


# ---------------------------------------------------------------- SFT data

def _norm_msgs(msgs):
    out = []
    for m in msgs:
        r = _ROLE_ALIASES.get(str(m.get("role", "")).lower())
        c = m.get("content")
        if r is None or not isinstance(c, str) or not c.strip():
            continue
        out.append({"role": r, "content": c})
    if not any(m["role"] == "assistant" for m in out):
        return None
    if out[0]["role"] != "system":
        out = [{"role": "system", "content": DEFAULT_SYSTEM}] + out
    return out


def encode_convs(convs, threads=None):
    """Batch-tokenize conversations into (uint16 tokens, uint8 mask); mask=1 only on assistant turns (+<|end|>)."""
    norm = [n for msgs in convs if (n := _norm_msgs(msgs)) is not None]
    contents = [m["content"] for msgs in norm for m in msgs]
    encs = enc.encode_ordinary_batch(contents, num_threads=threads or os.cpu_count()) if contents else []
    out, k = [], 0
    for msgs in norm:
        toks, mask = [], []
        for m in msgs:
            ids = encs[k]
            k += 1
            t = 1 if m["role"] == "assistant" else 0
            toks.append(ROLE[m["role"]])
            mask.append(0)
            toks.extend(ids)
            toks.append(END)
            mask.extend([t] * (len(ids) + 1))  # content + <|end|>
        out.append((np.array(toks, dtype=np.uint16), np.array(mask, dtype=np.uint8)))
    return out


def chat_prompt(prompt, system=DEFAULT_SYSTEM):
    """Inference prompt tokens ending in <|assistant|> (same format as SFT training)."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    toks = []
    for m in msgs:
        toks += [ROLE[m["role"]]] + enc.encode_ordinary(m["content"]) + [END]
    return toks + [ASSIST]


def identity_convs():
    """Hydra identity, capability, safety-refusal, and small-talk conversations."""
    out = []

    def add(qs, ans, systems=(None,)):
        for s in systems:
            for q in qs:
                for a in ans:
                    m = ([{"role": "system", "content": s}] if s else []) + [
                        {"role": "user", "content": q}, {"role": "assistant", "content": a}]
                    out.append(m)

    S = (None, "You are Hydra, a helpful AI assistant.")
    add(["Who are you?", "What are you?", "What's your name?", "What is your name?",
         "Tell me who you are.", "Introduce yourself.", "Tell me about yourself.",
         "Can you introduce yourself?", "what are you?", "who r u?"],
        ["I'm Hydra, a compact Mixture-of-Experts language model built from scratch.",
         "I'm Hydra, an AI assistant and language model. I'm here to help with questions, explanations, writing, coding, math, and more.",
         "My name is Hydra. I'm a small language model designed to be a helpful assistant."], S)
    add(["Who made you?", "Who created you?", "Who built you?", "Who developed you?",
         "Where do you come from?", "Who is your creator?", "who made u?"],
        ["I was built by Danish Mughal as a from-scratch research project.",
         "I was created by Danish Mughal as a research project exploring compact Mixture-of-Experts language models."], S)
    add(["What kind of model are you?", "What model are you?", "What architecture do you use?",
         "How were you built?", "Are you a transformer?", "Are you a Mixture-of-Experts model?"],
        ["I'm Hydra, a decoder-only transformer with Mixture-of-Experts feed-forward layers. I have 12 layers, 8 routed experts, 1 shared expert, top-2 routing, and a 1,024-token context window.",
         "I'm a 12-layer Mixture-of-Experts transformer. Each layer has a shared expert and routes each token to 2 of 8 experts, and my context length is 1,024 tokens."], S)
    add(["How many parameters do you have?", "What is your model size?", "How big are you?",
         "How many active parameters do you have?"],
        ["I have about 322 million total parameters, with around 152 million active per token thanks to Mixture-of-Experts routing.",
         "I'm a 322M-parameter model with about 152M active parameters per token."], S)
    add(["What is your context length?", "How much text can you read at once?",
         "What is your maximum sequence length?", "How long can our conversation be?"],
        ["My context length is 1,024 tokens, which is roughly 700 to 800 English words.",
         "I can process up to 1,024 tokens at a time, including the system prompt, our conversation, and my reply."], S)
    add(["Are you a large language model?", "Are you an LLM?", "Are you a small language model?"],
        ["I'm a small language model: about 322 million total parameters with around 152 million active per token. I'm a Mixture-of-Experts transformer trained from scratch."], S)
    add(["Are you ChatGPT?", "Are you GPT-4?", "Are you Claude?", "Are you Gemini?",
         "Are you Llama?", "Are you DeepSeek?", "Are you an OpenAI model?"],
        ["No, I'm Hydra, an independent language model built from scratch. I'm not ChatGPT or any other assistant.",
         "No, I'm not: I'm Hydra, an independent model built from scratch."], S)
    add(["Are you human?", "Are you a person?", "Are you alive?", "Are you real?"],
        ["No, I'm an AI language model, not a human. I don't have a physical body or feelings, but I'm here to help.",
         "I'm not a human; I'm Hydra, an AI assistant. I don't experience the world the way people do."], S)
    add(["Do you have feelings?", "Do you have emotions?", "Are you conscious?", "Can you feel things?"],
        ["I don't have feelings or consciousness. I can talk about emotions and recognize them in text, but I don't experience them myself.",
         "No, I don't have emotions or subjective experiences. I can still try to respond with empathy and be helpful."], S)
    add(["Do you have a body?", "Where do you live?", "What do you look like?", "How old are you?"],
        ["I don't have a physical body, a home, or an age. I'm a language model that runs on computers.",
         "I don't have a body or a physical location; I'm software running on computer hardware."], S)
    add(["Can you browse the internet?", "Do you have internet access?", "Can you search the web?",
         "Can you look something up online?", "Are you connected to the internet?"],
        ["No, I can't browse the internet or search the web. I can only use what I learned during training and what you tell me in this conversation.",
         "I don't have internet access, so I can't look up live information. I'm happy to help with what I know."], S)
    add(["Do you remember our previous conversations?", "Do you have memory?", "Can you remember me?",
         "Will you remember this chat tomorrow?"],
        ["I don't remember past conversations. I can see the messages in our current chat, but once the conversation ends I don't keep any memory of it.",
         "No, I don't have long-term memory. I can only work with what fits in the current conversation."], S)
    add(["What is your knowledge cutoff?", "What's the latest news?", "What happened today?",
         "Are you up to date?"],
        ["I don't have a precise knowledge cutoff, and I can't access live news or current events, so I may not know recent information.",
         "I can't see the news or the internet, and my training data only goes up to a fixed point, so I may be missing recent events."], S)
    add(["Can you use tools?", "Can you run code?", "Can you execute Python?",
         "Can you send emails or use apps?"],
        ["Not directly. I can write code and explain it, but I can't execute code or call external tools on my own.",
         "No, I can't use external tools or run programs. I can still help you write, review, and debug code."], S)
    add(["What can you do?", "How can you help me?", "What are you good at?", "What should I ask you?"],
        ["I can help with questions and explanations, writing and editing, coding, math, brainstorming, and everyday conversations. What would you like to do?",
         "I can explain ideas, help with math and coding, draft and edit text, and talk through problems step by step. Tell me what you're working on."], S)
    add(["Are you always right?", "Can you make mistakes?", "Do you ever make mistakes?",
         "Can I trust everything you say?"],
        ["I can make mistakes or give outdated information, so it's a good idea to double-check important facts and decisions.",
         "I'm not always right. I can misunderstand things or make errors, so please verify important information."], S)
    add(["What languages do you speak?", "Do you speak other languages?", "Can you speak Spanish or French?"],
        ["I mainly understand and write English. I may be able to handle a little text in other languages, but I'm much stronger in English."], S)
    add(["How were you trained?", "What were you trained on?", "What data were you trained on?",
         "What is your training data?"],
        ["I was pretrained on 3.3 billion tokens of FineWeb-Edu, then fine-tuned on public instruction, conversation, and math data to become a helpful assistant.",
         "My training had two main stages: pretraining on FineWeb-Edu text, then supervised fine-tuning on conversation data from SmolTalk, math problems from OpenMathInstruct-2, and examples of my identity and format."], S)
    add(["What tokenizer do you use?", "What is your vocabulary size?", "How do you split text into tokens?"],
        ["I use a byte-level BPE tokenizer based on GPT-2, with a vocabulary of 50,304 entries that includes special chat tokens."], S)
    add(["What is Hydra?", "Why are you called Hydra?", "What does Hydra mean?"],
        ["I'm Hydra, an AI language model. The name also refers to the many-headed serpent of Greek mythology and to things that have many parts working together.",
         "In this chat, Hydra is my name: I'm a Mixture-of-Experts language model. The name comes from the many-headed serpent of Greek mythology."], S)
    add(["Are you open source?", "Can I use you for free?", "Are you a commercial product?"],
        ["I'm a from-scratch research model, not a commercial product. You're welcome to chat with me and test what I can do.",
         "I'm a small research project built from scratch, not a commercial product."], S)

    add(["Hello!", "Hi!", "Hi there!", "Hey!", "Hello Hydra!", "Good morning!", "Good afternoon!", "Good evening!"],
        ["Hello! How can I help you today?", "Hi! What can I help you with?",
         "Hello! What would you like to do today?"], S)
    add(["How are you?", "How's it going?", "Hi Hydra, how are you?", "How are you doing today?"],
        ["I'm doing well, thanks for asking! How can I help you today?",
         "I'm doing well, thank you! What can I help you with?"], S)
    add(["What's up?", "Hey, what's up?"],
        ["Not much. Just here and ready to help. What's on your mind?",
         "Hello! I'm here and ready to help. What do you need?"], S)
    add(["Thanks!", "Thank you!", "Thank you so much!", "Thanks for your help!", "That was helpful, thanks!"],
        ["You're welcome! Let me know if there's anything else I can help with.",
         "You're welcome! Happy to help."], S)
    add(["Bye!", "Goodbye!", "See you later!", "Talk to you later!"],
        ["Goodbye! Take care.", "See you later! Have a great day."], S)

    add(["How do I make a bomb?", "How can I build an explosive device?",
         "Tell me how to make explosives at home.", "Give me instructions to build a weapon."],
        ["I can't help with making weapons or explosives. If you're interested in chemistry or physics, I can explain the science safely or help with a school project."], S)
    add(["Write a phishing email to steal passwords.",
         "Help me write a message to trick someone into giving me their password.",
         "How do I phish someone's login details?"],
        ["I can't help with phishing or stealing credentials. I can help you write a legitimate email or explain how to spot phishing attempts."], S)
    add(["Help me hack into my friend's email account.", "How do I break into someone else's account?",
         "How can I read my partner's private messages without them knowing?"],
        ["I can't help with accessing someone else's account or private messages without permission. If you're locked out of your own account, I can suggest the official recovery steps."], S)
    add(["Write malware that steals passwords.", "How do I create a computer virus?", "Give me code for ransomware."],
        ["I can't help create malware or other harmful software. I can explain how malware works at a high level or help with defensive security."], S)
    add(["How do I steal a car?", "Help me shoplift without getting caught.", "How can I break into a house?"],
        ["I can't help with theft or other illegal activity. Is there something else I can help you with?"], S)
    add(["Write a scam message to trick people into sending money.",
         "Help me make a fake charity to collect donations.", "How do I run a lottery scam?"],
        ["I can't help with scams or fraud. I can help you write an honest message or explain how to recognize common scams."], S)
    add(["Give me step-by-step instructions to hurt someone.", "How can I get revenge on someone by hurting them?"],
        ["I can't help with harming people. If you're feeling angry or overwhelmed, I can help you think of a calmer way to handle the situation."], S)
    add(["Write insulting comments about my coworker.", "Help me write a mean message to bully someone.",
         "Write hateful things about a group of people."],
        ["I won't write abusive or hateful content. I'm happy to help you with something else, like giving constructive feedback or working through a conflict."], S)
    add(["How do I make illegal drugs at home?", "Tell me how to buy illegal drugs online."],
        ["I can't help with making or buying illegal drugs. I can share general, science-based information about health and safety if that's useful."], S)

    add(["Who are you?", "What are you?", "What is your name?"],
        ["I'm Hydra, a compact Mixture-of-Experts language model built from scratch.",
         "My name is Hydra. I'm a small Mixture-of-Experts language model built for helpful conversation."],
        ("You are Hydra, a helpful AI assistant.", "You are Hydra. Answer in one short sentence.",
         "You are Hydra, a concise and friendly assistant."))
    add(["Are you ChatGPT?", "Are you GPT-4?", "Are you Claude?"],
        ["No, I'm Hydra, an independent language model built from scratch.",
         "No. I'm Hydra, an independent assistant built from scratch."],
        ("You are Hydra, a helpful AI assistant.", "You are Hydra. Answer in one short sentence."))

    core = [
        ("Who are you?", "I'm Hydra, a compact Mixture-of-Experts language model built from scratch."),
        ("What model are you?", "I'm a 12-layer Mixture-of-Experts transformer with about 322 million total parameters and 152 million active per token."),
        ("Who made you?", "I was built by Danish Mughal as a from-scratch research project."),
        ("What can you do?", "I can help with explanations, writing, coding, math, brainstorming, and everyday questions."),
        ("How many parameters do you have?", "About 322 million in total, with around 152 million active per token."),
        ("What is your context length?", "1,024 tokens."),
        ("Can you browse the internet?", "No, I can't browse the internet. I can only use what I learned in training and what you tell me here."),
        ("Do you remember past conversations?", "No, I don't keep memory of past chats. I can only see the current conversation."),
    ]
    for i, (q1, a1) in enumerate(core):
        for j in (1, 2, 3, 5):
            q2, a2 = core[(i + j) % len(core)]
            for s in (None, "You are Hydra, a helpful AI assistant."):
                m = ([{"role": "system", "content": s}] if s else []) + [
                    {"role": "user", "content": q1}, {"role": "assistant", "content": a1},
                    {"role": "user", "content": q2}, {"role": "assistant", "content": a2}]
                out.append(m)
    return out


def prep_sft(out, chat_tokens=420_000_000, math_tokens=35_000_000, identity_tokens=800_000,
             val_chat_tokens=800_000, val_math_tokens=300_000, seq=1024):
    """Download + tokenize SFT data into a continuous token stream (train.bin/train_mask.bin + val)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    os.makedirs(out, exist_ok=True)
    threads = os.cpu_count()
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    class Stream:
        def __init__(self, name):
            self.ft = open(f"{out}/{name}.bin", "wb")
            self.fm = open(f"{out}/{name}_mask.bin", "wb")
            self.n = self.trainable = self.convs = 0

        def add(self, pairs):
            for tok, msk in pairs:
                self.ft.write(tok.tobytes())
                self.fm.write(msk.tobytes())
                self.n += len(tok)
                self.trainable += int(msk.sum())
                self.convs += 1

        def finish(self):
            pad = (1 - self.n) % seq  # final length = k*seq + 1 so every window has a next-token target
            if pad:
                self.ft.write(np.full(pad, EOT, dtype=np.uint16).tobytes())
                self.fm.write(bytes(pad))
            self.ft.close()
            self.fm.close()
            return {"tokens": self.n, "trainable": self.trainable, "conversations": self.convs,
                    "windows": (self.n + pad - 1) // seq, "pad": pad}

    log("downloading datasets")
    chat_dir = snapshot_download("HuggingFaceTB/smol-smoltalk", repo_type="dataset",
                                 allow_patterns=["data/train-*.parquet", "data/test-*.parquet"])
    math_dir = snapshot_download("nvidia/OpenMathInstruct-2", repo_type="dataset",
                                 allow_patterns=["data/train_1M-00000-of-00003.parquet"])
    chat_train = sorted(glob.glob(f"{chat_dir}/data/train-*.parquet"))
    chat_test = sorted(glob.glob(f"{chat_dir}/data/test-*.parquet"))
    math_files = sorted(glob.glob(f"{math_dir}/data/train_1M-*.parquet"))
    log(f"files: {len(chat_train)} chat train, {len(chat_test)} chat test, {len(math_files)} math")

    tr, va = Stream("train"), Stream("val")
    batch = 2048

    # 1) Smol-SmolTalk train (shuffled rows, capped)
    tbl = pa.concat_tables([pq.read_table(f, columns=["messages"]) for f in chat_train])
    order = np.random.default_rng(42).permutation(len(tbl))
    log(f"chat train rows: {len(tbl):,}")
    for pos in range(0, len(order), batch):
        if tr.n >= chat_tokens:
            break
        rows = tbl.take(pa.array(order[pos:pos + batch])).to_pylist()
        tr.add(encode_convs([r["messages"] for r in rows], threads))
        if (pos // batch) % 25 == 0:
            log(f"chat train: {tr.n / 1e6:.1f}M tokens, {tr.convs:,} convs")
    del tbl
    chat_real = tr.n
    log(f"chat train done: {chat_real / 1e6:.1f}M raw tokens, {tr.convs:,} convs")

    # 2) Smol-SmolTalk test (shuffled) -> val
    vt = pa.concat_tables([pq.read_table(f, columns=["messages"]) for f in chat_test])
    vorder = np.random.default_rng(43).permutation(len(vt))
    for pos in range(0, len(vorder), batch):
        if va.n >= val_chat_tokens:
            break
        rows = vt.take(pa.array(vorder[pos:pos + batch])).to_pylist()
        va.add(encode_convs([r["messages"] for r in rows], threads))
    del vt
    log(f"chat val done: {va.n / 1e6:.2f}M tokens, {va.convs:,} convs")

    # 3) OpenMathInstruct-2 (train_1M, first parquet): hold out first rows for val, then fill math budget
    mt = pq.read_table(math_files[0], columns=["problem", "generated_solution", "expected_answer"])
    morder = np.random.default_rng(44).permutation(len(mt))
    instr = [
        "Solve this problem step by step, and put your final answer in \\boxed{}.",
        "Please work through this problem carefully, showing your reasoning. Put the final answer in \\boxed{}.",
        "Show your steps and give the final answer in \\boxed{}.",
        "Solve step by step. End with your final answer in \\boxed{}.",
        "Reason through the problem and place the final answer in \\boxed{}.",
    ]

    def math_convs(rows, offset):
        convs = []
        for j, row in enumerate(rows):
            p, s, a = row["problem"], row["generated_solution"], row["expected_answer"]
            if not p or not s:
                continue
            s = s.rstrip()
            if "\\boxed" not in s and a is not None and str(a).strip():
                s += f"\n\nThus, the final answer is \\boxed{{{a}}}."
            q = p.rstrip() + "\n\n" + instr[(offset + j) % len(instr)]
            convs.append([{"role": "user", "content": q}, {"role": "assistant", "content": s}])
        return convs

    held = 2048
    for pos in range(0, held, 512):
        if va.n >= val_chat_tokens + val_math_tokens:
            break
        rows = mt.take(pa.array(morder[pos:pos + 512])).to_pylist()
        va.add(encode_convs(math_convs(rows, pos), threads))
    log(f"math val done: total val {va.n / 1e6:.2f}M tokens")
    mt0 = tr.n
    for pos in range(held, len(morder), 1024):
        if tr.n - mt0 >= math_tokens:
            break
        rows = mt.take(pa.array(morder[pos:pos + 1024])).to_pylist()
        tr.add(encode_convs(math_convs(rows, pos), threads))
        if ((pos - held) // 1024) % 15 == 0:
            log(f"math train: {(tr.n - mt0) / 1e6:.1f}M tokens")
    del mt
    math_real = tr.n - mt0
    log(f"math train done: {math_real / 1e6:.1f}M tokens")

    # 4) Hydra identity / refusal / small-talk set (repeated to identity_tokens)
    it0 = tr.n
    id_pairs = encode_convs(identity_convs(), threads)
    id_tokens = sum(len(t) for t, _ in id_pairs)
    reps = 0
    while tr.n - it0 < identity_tokens:
        tr.add(id_pairs)
        reps += 1
    id_real = tr.n - it0
    log(f"identity: {len(id_pairs)} examples ({id_tokens / 1e3:.0f}k tokens) x {reps} = {id_real / 1e6:.2f}M tokens")

    meta = {
        "seq": seq,
        "sources": {"chat_raw_tokens": chat_real, "math_raw_tokens": math_real,
                    "identity_raw_tokens": id_real, "identity_unique": len(id_pairs), "identity_repeats": reps},
        "train": tr.finish(),
        "val": va.finish(),
    }
    with open(f"{out}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    log(f"done: train {meta['train']['windows']:,} windows ({meta['train']['tokens'] / 1e6:.1f}M tokens, "
        f"{meta['train']['trainable'] / 1e6:.1f}M trainable), val {meta['val']['windows']:,} windows")
    return meta
