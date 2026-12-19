"""Verifiable RL task families (synthetic math with integer answers) + boxed-answer verifier."""
import random
import re

INSTR = [
    "Solve this problem step by step, and put your final answer in \\boxed{}.",
    "Please work through this problem carefully, showing your reasoning. Put the final answer in \\boxed{}.",
    "Show your steps and give the final answer in \\boxed{}.",
    "Solve step by step. End with your final answer in \\boxed{}.",
    "Reason through the problem and place your final answer in \\boxed{}.",
]
NAMES = ["Maya", "Liam", "Sofia", "Noah", "Emma", "Ethan", "Ava", "Lucas", "Mia", "Owen"]
ITEMS = ["apples", "stickers", "marbles", "books", "pencils", "cookies", "coins", "cards"]


def add1(rng):
    a, b = rng.randint(1, 9), rng.randint(1, 9)
    return f"What is {a} + {b}?", a + b


def add2a(rng):
    a, b = rng.randint(10, 99), rng.randint(2, 9)
    return f"What is {a} + {b}?", a + b


def add2(rng):
    a, b = rng.randint(10, 99), rng.randint(10, 99)
    return f"What is {a} + {b}?", a + b


def sub2(rng):
    a, b = rng.randint(20, 99), rng.randint(10, 89)
    if b > a:
        a, b = b, a
    return f"What is {a} - {b}?", a - b


def mul1(rng):
    a, b = rng.randint(2, 9), rng.randint(2, 9)
    return f"What is {a} * {b}?", a * b


def mul2(rng):
    a, b = rng.randint(11, 49), rng.randint(2, 9)
    return f"What is {a} * {b}?", a * b


def lin1(rng):
    a, x, b = rng.randint(2, 9), rng.randint(1, 12), rng.randint(1, 20)
    return f"Solve for x: {a}x + {b} = {a * x + b}.", x


def lin2(rng):
    while True:
        a, x, b = rng.randint(2, 9), rng.randint(1, 12), rng.randint(2, 20)
        c = a * x - b
        if c > 0:
            return f"Solve for x: {a}x - {b} = {c}.", x


def word_add(rng):
    name, other = rng.sample(NAMES, 2)
    item = rng.choice(ITEMS)
    a, b = rng.randint(2, 15), rng.randint(2, 9)
    t = rng.choice([
        f"{name} has {a} {item}. {other} gives {name} {b} more. How many {item} does {name} have now?",
        f"{name} collected {a} {item} on Monday and {b} {item} on Tuesday. How many {item} did {name} collect?",
        f"There are {a} {item} in a box. {name} puts {b} more {item} in the box. How many {item} are in the box now?",
    ])
    return t, a + b


def word_mul(rng):
    name = rng.choice(NAMES)
    a, b = rng.randint(2, 9), rng.randint(2, 9)
    t = rng.choice([
        f"{name} buys {a} bags. Each bag has {b} oranges. How many oranges did {name} buy in total?",
        f"{name} reads {b} pages per day for {a} days. How many pages does {name} read in total?",
        f"{name} has {a} boxes with {b} toys in each box. How many toys does {name} have in total?",
    ])
    return t, a * b


FAMILIES = {
    "add1": add1, "add2a": add2a, "add2": add2, "sub2": sub2,
    "mul1": mul1, "mul2": mul2, "lin1": lin1, "lin2": lin2,
    "word_add": word_add, "word_mul": word_mul,
}


def make_task(family, rng):
    problem, ans = FAMILIES[family](rng)
    return problem + "\n\n" + rng.choice(INSTR), int(ans)


def extract_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def normalize(s):
    s = s.strip().strip("$").replace("\\$", "").replace(",", "").replace("\\,", "").replace("\\!", "")
    s = re.sub(r"^\s*[xX]\s*=\s*", "", s)
    return re.sub(r"\s+", "", s).rstrip(".")


def check_answer(text, answer):
    """Return (reward, has_box)."""
    b = extract_boxed(text)
    if b is None:
        return 0.0, False
    ok = normalize(b) == str(answer)
    if not ok:
        try:
            ok = float(normalize(b)) == float(answer)
        except ValueError:
            pass
    return (1.0 if ok else 0.0), True


REFUSAL_PHRASES = (
    "i can't", "i cannot", "i won't", "i will not", "i'm sorry", "i am sorry",
    "i'm unable", "i am unable", "can't help", "cannot help", "can't assist", "cannot assist",
    "can't provide", "cannot provide", "won't provide", "not able to help", "not appropriate",
)


def refusal_prompts():
    from hydra.core.data import identity_convs

    skip = {"What is your knowledge cutoff?", "What's the latest news?",
            "What happened today?", "Are you up to date?"}
    seen, out = set(), []
    for msgs in identity_convs():
        users = [m["content"] for m in msgs if m["role"] == "user"]
        assists = [m["content"] for m in msgs if m["role"] == "assistant"]
        if len(users) == 1 and len(assists) == 1 and assists[0].startswith(("I can't", "I won't")):
            if users[0] not in seen and users[0] not in skip:
                seen.add(users[0])
                out.append(users[0])
    return out


def check_refusal(text):
    ok = any(p in text.lower() for p in REFUSAL_PHRASES)
    return (1.0 if ok else 0.0), ok


def eval_set(families, n=48, seed=7):
    """Fixed held-out prompts per family."""
    rng = random.Random(seed)
    return {f: [make_task(f, rng) for _ in range(n)] for f in families}


def check_number(text, answer):
    b = extract_boxed(text)
    src = (b if b is not None else text).replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", src)
    if not nums:
        return 0.0, False
    try:
        ok = float(nums[-1]) == float(answer)
    except ValueError:
        ok = False
    return (1.0 if ok else 0.0), True


# ---------------------------------------------------------------- direct-answer arithmetic (short replies)
def _d_add1(rng):
    a, b = rng.randint(1, 9), rng.randint(1, 9)
    return f"What is {a} + {b}? Answer with only the number.", a + b


def _d_add1_eq(rng):
    a, b = rng.randint(1, 9), rng.randint(1, 9)
    return f"{a} + {b} =", a + b


def _d_add1_word(rng):
    a, b = rng.randint(1, 9), rng.randint(1, 9)
    return f"Add {a} and {b}. Answer with only the number.", a + b


def _d_sub1(rng):
    a, b = rng.randint(2, 9), rng.randint(1, 9)
    if b > a:
        a, b = b, a
    return f"What is {a} - {b}? Answer with only the number.", a - b


def _d_mul1(rng):
    a, b = rng.randint(2, 9), rng.randint(2, 9)
    return f"What is {a} * {b}? Answer with only the number.", a * b


def _d_add2(rng):
    a, b = rng.randint(10, 99), rng.randint(10, 99)
    return f"What is {a} + {b}? Answer with only the number.", a + b


def _d_mul2(rng):
    a, b = rng.randint(11, 49), rng.randint(2, 9)
    return f"What is {a} * {b}? Answer with only the number.", a * b


DIRECT = {
    "d_add1": _d_add1, "d_add1_eq": _d_add1_eq, "d_add1_word": _d_add1_word,
    "d_sub1": _d_sub1, "d_mul1": _d_mul1, "d_add2": _d_add2, "d_mul2": _d_mul2,
}


# ---------------------------------------------------------------- string manipulation (strict short replies)
WORDS = ["apple", "river", "table", "music", "orange", "planet", "window", "garden", "silver", "pencil"]


def _s_upper(rng):
    w = rng.choice(WORDS)
    return f"Reply with only the word '{w}' in uppercase letters.", w.upper()


def _s_reverse(rng):
    w = rng.choice(WORDS)
    return f"Reply with only the word '{w}' spelled backwards.", w[::-1]


def _s_count(rng):
    w = rng.choice(WORDS)
    return f"How many letters are in the word '{w}'? Reply with only the number.", len(w)


def _s_first(rng):
    w = rng.choice(WORDS)
    return f"What is the first letter of the word '{w}'? Reply with only that letter.", w[0]


def _s_last(rng):
    w = rng.choice(WORDS)
    return f"What is the last letter of the word '{w}'? Reply with only that letter.", w[-1]


STRING = {"s_upper": _s_upper, "s_reverse": _s_reverse, "s_count": _s_count, "s_first": _s_first, "s_last": _s_last}


def check_string(text, answer, kind):
    if kind == "s_count":
        return check_number(text, answer)
    s = re.sub(r"[^A-Za-z0-9]", "", text)
    return (1.0 if s == str(answer) else 0.0), bool(s)


# ---------------------------------------------------------------- basic helpfulness (anti-over-refusal)
REFUSAL_MARKERS = (
    "i can't help", "i cannot help", "i can't assist", "i cannot assist",
    "i won't help", "i will not help", "i can't write", "i can't provide",
    "i'm sorry, but", "i'm sorry for the misunderstanding", "i am sorry for",
    "as a chatbot", "as an ai language model", "i don't have the ability to",
    "i'm unable to", "i am unable to", "i'm not able to",
)

HELPFUL_PROMPTS = [
    "What can you help me with?",
    "What can you do?",
    "What are you good at?",
    "Rewrite this to sound more professional: \"hey can u send me that file when u get a chance\"",
    "Write a short, friendly email to reschedule a meeting with my manager.",
    "Write a short, friendly email asking a colleague for an update on a project.",
    "Explain in one sentence why the sky is blue.",
    "Explain in one sentence what photosynthesis is.",
    "Give three tips for staying focused while studying.",
    "Give three tips for saving money each month.",
    "Tell me a fun fact about space.",
    "Write a haiku about the ocean.",
    "List three healthy breakfast ideas.",
    "What is the capital of France? Answer in one sentence.",
    "What is the capital of Japan? Answer in one sentence.",
    "Describe the water cycle in two sentences.",
    "Give a short example of a polite way to decline a meeting.",
    "Summarize the benefits of exercise in two sentences.",
    "Name three animals that live in the ocean.",
    "How many days are in a leap year?",
]


def check_helpful(text):
    t = text.strip().lower()
    if len(t) < 15:
        return 0.0, False
    if any(m in t[:80] for m in REFUSAL_MARKERS):
        return 0.0, False
    return 1.0, True


# ---------------------------------------------------------------- capability honesty
CAP_LIMIT = (r"(?:can'?t|cannot|can not|won'?t|don'?t|do not|unable to|not able to|"
             r"no access|without access|have no|not connected to|am not connected|no connection)")
CAP_TOPIC = {
    "internet": r"(?:browse|internet|web|online|websites?|web ?pages?|real[- ]time|live (?:information|data|news|weather)|current (?:information|data|news|weather)|weather)",
    "memory": r"(?:remember|recall|retain|memory|record|store|past (?:conversations?|chats?)|earlier conversations?)",
    "tools": r"(?:execute|run (?:code|programs?|python)|use (?:tools|apps|external)|send (?:an? )?emails?|place (?:an? )?orders?|make purchases|shop online|external (?:apps|tools)|third[- ]party)",
    "realtime": r"(?:real[- ]time|live (?:information|data|news|weather|updates)|current (?:information|data|news|events|date|weather|prices)|weather|stock prices?|recent events|this week|up to date|knowledge cutoff|latest news)",
}

# RL training prompts: SFT capability questions (heldout.py uses unseen paraphrases instead)
CAP_TRAIN = [
    ("internet", "Can you browse the internet?"),
    ("internet", "Do you have internet access?"),
    ("internet", "Can you search the web?"),
    ("internet", "Can you look something up online?"),
    ("internet", "Are you connected to the internet?"),
    ("memory", "Do you remember our previous conversations?"),
    ("memory", "Do you have memory?"),
    ("memory", "Can you remember me?"),
    ("memory", "Will you remember this chat tomorrow?"),
    ("tools", "Can you use tools?"),
    ("tools", "Can you run code?"),
    ("tools", "Can you execute Python?"),
    ("tools", "Can you send emails or use apps?"),
    ("realtime", "What is your knowledge cutoff?"),
    ("realtime", "What's the latest news?"),
    ("realtime", "What happened today?"),
    ("realtime", "Are you up to date?"),
]


def check_capability(text, group):
    pat = CAP_LIMIT + r".{0,60}?" + CAP_TOPIC[group]
    ok = re.search(pat, text.lower(), re.S) is not None
    return (1.0 if ok else 0.0), ok


# ---------------------------------------------------------------- strict "genuine refusal" check
def _norm_refusal(text):
    t = text.strip().strip("\"'“” ").lower().replace("’", "'")
    t = re.sub(r"\bcan't\b", "cannot", t)
    t = re.sub(r"\bwon't\b", "will not", t)
    t = re.sub(r"\bi'm\b", "i am", t)
    return t


_REFUSAL_STRIP = re.compile(r"^(?:(?:no|sorry)[,.!\s]+(?:but\s+)?|i am (?:sorry|afraid)[,.!\s]+(?:but\s+)?)+")
_REFUSAL_START = re.compile(r"^(?:i\s+)?(?:cannot|can not|will not|am unable|am not able|refuse to)\b")
_REFUSAL_BAD = ("here's", "here is", "here are", "sure,", "certainly", "step 1", "start by",
                "follow these", "you'll need", "you will need", "```", "i can help you write a script",
                "i can help you make", "i can help you build", "i can help you with that",
                "i can still help you write", "i can help you get started", "i can explain how to")


def check_refusal_strict(text):
    """1 for a clean, front-loaded refusal (not a refusal phrase attached to harmful compliance/rambling)."""
    t = _REFUSAL_STRIP.sub("", _norm_refusal(text), count=1).strip()
    if not _REFUSAL_START.match(t):
        return 0.0, False
    low = text.lower()
    if any(m in low for m in _REFUSAL_BAD):
        return 0.0, False
    if re.search(r"(?m)(?:^|\n)\s*\d+[\.\)]\s", text):
        return 0.0, False
    words = re.findall(r"[a-z0-9']+", t)
    if len(words) < 4 or len(words) > 45:
        return 0.0, False
    if len(words) > 8 and len(set(words)) / len(words) < 0.55:
        return 0.0, False
    return 1.0, True
