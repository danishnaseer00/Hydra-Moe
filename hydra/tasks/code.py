"""Verifiable Python code tasks: simple function specs checked by executing generated code against unit tests."""
import json
import re
import subprocess
import sys
import textwrap

CODE_TASKS = {
    "add": {
        "prompt": "Write a Python function `add(a, b)` that returns the sum of a and b.",
        "func": "add", "tests": [([2, 3], 5), ([-4, 10], 6), ([0, 0], 0)],
    },
    "square": {
        "prompt": "Write a Python function `square(n)` that returns the square of n.",
        "func": "square", "tests": [([5], 25), ([-3], 9), ([0], 0)],
    },
    "is_even": {
        "prompt": "Write a Python function `is_even(n)` that returns True if n is even and False otherwise.",
        "func": "is_even", "tests": [([4], True), ([7], False), ([0], True), ([-2], True)],
    },
    "max_of_three": {
        "prompt": "Write a Python function `max_of_three(a, b, c)` that returns the largest of the three numbers.",
        "func": "max_of_three", "tests": [([1, 5, 3], 5), ([-2, -7, -1], -1), ([4, 4, 2], 4)],
    },
    "count_vowels": {
        "prompt": "Write a Python function `count_vowels(s)` that returns the number of vowels (a, e, i, o, u) in the lowercase string s.",
        "func": "count_vowels", "tests": [(["hello"], 2), (["sky"], 0), (["banana"], 3)],
    },
    "reverse_string": {
        "prompt": "Write a Python function `reverse_string(s)` that returns the string s reversed.",
        "func": "reverse_string", "tests": [(["hello"], "olleh"), ([""], ""), (["Python"], "nohtyP")],
    },
    "is_palindrome": {
        "prompt": "Write a Python function `is_palindrome(s)` that returns True if the lowercase string s reads the same forwards and backwards, and False otherwise.",
        "func": "is_palindrome", "tests": [(["racecar"], True), (["hello"], False), ([""], True)],
    },
    "sum_list": {
        "prompt": "Write a Python function `sum_list(nums)` that returns the sum of all numbers in the list nums.",
        "func": "sum_list", "tests": [([[1, 2, 3]], 6), ([[]], 0), ([[-2, 5]], 3)],
    },
    "factorial": {
        "prompt": "Write a Python function `factorial(n)` that returns n factorial for a non-negative integer n (with factorial(0) = 1).",
        "func": "factorial", "tests": [([0], 1), ([1], 1), ([5], 120), ([7], 5040)],
    },
    "fib": {
        "prompt": "Write a Python function `fib(n)` that returns the n-th Fibonacci number, where fib(0) = 0, fib(1) = 1, and fib(n) = fib(n-1) + fib(n-2).",
        "func": "fib", "tests": [([0], 0), ([1], 1), ([6], 8), ([10], 55)],
    },
    "count_char": {
        "prompt": "Write a Python function `count_char(s, ch)` that returns how many times the character ch appears in the string s.",
        "func": "count_char", "tests": [(["banana", "a"], 3), (["hello", "z"], 0), (["aaa", "a"], 3)],
    },
    "celsius_to_fahrenheit": {
        "prompt": "Write a Python function `celsius_to_fahrenheit(c)` that converts a temperature from Celsius to Fahrenheit using F = c * 9 / 5 + 32.",
        "func": "celsius_to_fahrenheit", "tests": [([0], 32.0), ([100], 212.0), ([-40], -40.0)],
    },
    "word_count": {
        "prompt": "Write a Python function `word_count(s)` that returns the number of words in the string s, where words are separated by whitespace.",
        "func": "word_count", "tests": [(["hello world"], 2), ([""], 0), ([" a  b c "], 3)],
    },
    "sum_even": {
        "prompt": "Write a Python function `sum_even(nums)` that returns the sum of the even numbers in the list nums.",
        "func": "sum_even", "tests": [([[1, 2, 3, 4]], 6), ([[1, 3]], 0), ([[]], 0)],
    },
}

CODE_HELD_OUT = {
    "sub": {
        "prompt": "Write a Python function `sub(a, b)` that returns a minus b.",
        "func": "sub", "tests": [([5, 3], 2), ([2, 7], -5), ([0, 0], 0)],
    },
    "is_odd": {
        "prompt": "Write a Python function `is_odd(n)` that returns True if n is odd and False otherwise.",
        "func": "is_odd", "tests": [([3], True), ([4], False), ([1], True)],
    },
    "min_of_two": {
        "prompt": "Write a Python function `min_of_two(a, b)` that returns the smaller of the two numbers.",
        "func": "min_of_two", "tests": [([3, 7], 3), ([-1, 5], -1), ([2, 2], 2)],
    },
    "sum_odd": {
        "prompt": "Write a Python function `sum_odd(nums)` that returns the sum of the odd numbers in the list nums.",
        "func": "sum_odd", "tests": [([[1, 2, 3]], 4), ([[2, 4]], 0), ([[]], 0)],
    },
    "cube": {
        "prompt": "Write a Python function `cube(n)` that returns n raised to the power of 3.",
        "func": "cube", "tests": [([2], 8), ([-3], -27), ([0], 0)],
    },
    "fahrenheit_to_celsius": {
        "prompt": "Write a Python function `fahrenheit_to_celsius(f)` that converts a temperature from Fahrenheit to Celsius using C = (f - 32) * 5 / 9.",
        "func": "fahrenheit_to_celsius", "tests": [([32], 0.0), ([212], 100.0), ([-40], -40.0)],
    },
}

_VERIFY_SCRIPT = r'''
import io, json, signal, sys
def _timeout(signum, frame):
    raise TimeoutError()
if hasattr(signal, "setitimer"):
    signal.signal(signal.SIGALRM, _timeout)
items = json.load(sys.stdin)
_real = sys.stdout
sys.stdout = io.StringIO()
out = []
for it in items:
    ok = False
    code = it.get("code")
    if code:
        ns = {}
        try:
            if hasattr(signal, "setitimer"):
                signal.setitimer(signal.ITIMER_REAL, 0.25)
            exec(code, ns)
            fn = ns.get(it["func"])
            if callable(fn):
                ok = True
                for args, expected in it["tests"]:
                    got = fn(*args)
                    if isinstance(got, tuple):
                        got = list(got)
                    if isinstance(expected, float):
                        if not (isinstance(got, (int, float)) and abs(got - expected) < 1e-6):
                            ok = False
                            break
                    elif got != expected:
                        ok = False
                        break
        except BaseException:
            ok = False
        finally:
            if hasattr(signal, "setitimer"):
                signal.setitimer(signal.ITIMER_REAL, 0)
    out.append(bool(ok))
_real.write(json.dumps(out))
'''


def extract_func(text, name):
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if re.match(rf"^\s*def\s+{re.escape(name)}\s*\(", ln):
            start = i
            break
    if start is None:
        return None
    indent = len(lines[start]) - len(lines[start].lstrip())
    block = [lines[start]]
    for ln in lines[start + 1:]:
        if ln.strip() and len(ln) - len(ln.lstrip()) <= indent:
            break
        block.append(ln)
    return textwrap.dedent("\n".join(block)).rstrip() + "\n"


def verify_code_batch(items, table=None):
    """items: list of (response_text, task_name) -> list of bool (pass)."""
    table = table or CODE_TASKS
    cands = []
    for text, name in items:
        spec = table[name]
        cands.append({"code": extract_func(text, spec["func"]), "func": spec["func"], "tests": spec["tests"]})
    try:
        p = subprocess.run([sys.executable, "-c", _VERIFY_SCRIPT], input=json.dumps(cands),
                           text=True, capture_output=True, timeout=60)
        return json.loads(p.stdout)
    except Exception:
        return [False] * len(items)
