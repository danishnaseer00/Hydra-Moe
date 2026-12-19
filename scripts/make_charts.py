"""Generate README SVG assets from results/hydra-*.json (stdlib only).

Usage: python scripts/make_charts.py
Outputs: assets/banner.svg, assets/architecture.svg, assets/heldout_progress.svg,
         assets/rl3_scorecard.svg, assets/pipeline.svg, assets/tags/*.svg
"""
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
TAGS = ASSETS / "tags"

# Anthropic-inspired warm editorial palette
PAGE = "#F0EEE6"
BG = "#FAF8F2"
PANEL = "#F4F1E8"
INK = "#1F1E1B"
BODY = "#3D3A34"
MUTED = "#6F6A61"
FAINT = "#8D887F"
BORDER = "#E4DED2"
GRID = "#E7E2D8"
TRACK = "#ECE7DC"
CLAY = "#D97757"
CLAY_INK = "#B4502C"
CLAY_SOFT = "#FBEDE6"
GREEN = "#1D9B7C"
GREEN_INK = "#146B56"
GREEN_SOFT = "#E7EFE5"
AMBER = "#DDA01C"
AMBER_INK = "#8A640F"
SLATE = "#6E6B64"
SLATE_INK = "#55524B"
SAND = "#EFEBE1"
SAND_DARK = "#DDD6C8"

SANS = "'Helvetica Neue', Helvetica, Arial, sans-serif"
SERIF = "Georgia, 'Times New Roman', serif"


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def esc(s):
    return escape(str(s))


def fmt(x):
    return f"{x:.1f}" if isinstance(x, float) else str(x)


def text(x, y, s, size=16, fill=INK, weight=400, anchor="start", ls=None, family=SANS, extra=""):
    attrs = [
        f'x="{fmt(x)}"', f'y="{fmt(y)}"', f'font-size="{size}"',
        f'fill="{fill}"', f'font-weight="{weight}"', f'text-anchor="{anchor}"',
        f'font-family="{family}"',
    ]
    if ls is not None:
        attrs.append(f'letter-spacing="{ls}"')
    if extra:
        attrs.append(extra)
    return f'<text {" ".join(attrs)}>{esc(s)}</text>'


def circle(cx, cy, r, fill, extra=""):
    extra_s = f" {extra}" if extra else ""
    return f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{r}" fill="{fill}"{extra_s}/>'


def line(x1, y1, x2, y2, stroke, width=1.2, extra=""):
    extra_s = f" {extra}" if extra else ""
    return (
        f'<line x1="{fmt(x1)}" y1="{fmt(y1)}" x2="{fmt(x2)}" y2="{fmt(y2)}" '
        f'stroke="{stroke}" stroke-width="{width}"{extra_s}/>'
    )


def rect(x, y, w, h, rx, fill, stroke="none", sw=1, extra=""):
    return (
        f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" '
        f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{(" " + extra) if extra else ""}/>'
    )


def svg_doc(w, h, title, desc, body, bg=BG, border=True, rx=20):
    frame = (
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="{rx}" fill="{bg}" '
        f'stroke="{BORDER if border else "none"}" stroke-width="1.2"/>\n'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="chart-title chart-desc">\n'
        f'<title id="chart-title">{esc(title)}</title>\n'
        f'<desc id="chart-desc">{esc(desc)}</desc>\n'
        + frame
        + "\n".join(body)
        + "\n</svg>\n"
    )


def legend(y, items, x=48, gap=34, size=16.5):
    out = []
    cur = x
    for label, color in items:
        out.append(circle(cur + 5.5, y - 5, 5.5, color))
        out.append(text(cur + 18, y, label, size=size, fill="#2B2925", weight=500))
        cur += 18 + len(label) * size * 0.545 + gap
    return out


def pct(v):
    return f"{v * 100:.0f}%"


# ---------------------------------------------------------------- charts

def chart_progress():
    names = ["hydra-sft", "hydra-rl", "hydra-rl2", "hydra-rl3"]
    runs = [load(n) for n in names]
    stages = ["SFT", "RL1", "RL2", "RL3"]
    sublabels = ["chat baseline", "code · arith · safety", "basics · 40 steps", "strict + honesty · final"]

    series = [
        ("Arithmetic · fresh pairs", CLAY, CLAY_INK, [r["arith_train_fmt"]["sample"] for r in runs]),
        ("Strict refusals", GREEN, GREEN_INK, [r["refusal"]["strict_sample"] for r in runs]),
        ("Capability honesty", AMBER, AMBER_INK, [r["capability"]["sample"] for r in runs]),
        ("New code tasks", SLATE, SLATE_INK, [r["code"]["sample"] for r in runs]),
    ]

    w, h = 1200, 648
    x0, x1 = 118, 985
    y_top, y_bot = 172, 540
    xs = [x0 + i * (x1 - x0) / 3 for i in range(4)]

    body = []
    body.append(text(48, 60, "Held-out performance across RL stages", size=35, weight=700, ls="-0.7", family=SERIF))
    body.append(text(1152, 60, "Clean held-out suite · sampled (G = 8)", size=16.5, fill=MUTED, weight=500, anchor="end"))
    body.append(text(48, 86, "Pass rate on prompts never seen during RL training.", size=14.5, fill=MUTED))
    body += legend(122, [(label, color) for label, color, _, _ in series])

    for t in (0, 20, 40, 60, 80, 100):
        y = y_bot - t / 100 * (y_bot - y_top)
        body.append(line(110, y, 1164, y, GRID, 1.2 if t else 1.6))
        body.append(text(88, y + 5.5, f"{t}%", size=15.5, fill=FAINT, weight=450, anchor="end"))

    body.append(
        f'<text transform="translate(28 {fmt((y_top + y_bot) / 2)}) rotate(-90)" '
        f'font-size="14.5" fill="{MUTED}" text-anchor="middle" letter-spacing="0.2" '
        f'font-family="{SANS}">held-out pass rate</text>'
    )

    for _, color, _, vals in series:
        pts = [(xs[i], y_bot - vals[i] * (y_bot - y_top)) for i in range(4)]
        d = "M " + " L ".join(f"{fmt(px)} {fmt(py)}" for px, py in pts)
        body.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
    for _, color, _, vals in series:
        pts = [(xs[i], y_bot - vals[i] * (y_bot - y_top)) for i in range(4)]
        body.append(circle(pts[3][0], pts[3][1], 11, color, 'opacity="0.14"'))
        for i, (px, py) in enumerate(pts):
            body.append(circle(px, py, 7.4 if i == 3 else 6.4, color))

    ends = sorted(
        [(y_bot - vals[3] * (y_bot - y_top), color_ink, pct(vals[3])) for _, _, color_ink, vals in series],
        key=lambda t: t[0],
    )
    adjusted = []
    for raw_y, color_ink, label in ends:
        y = raw_y
        if adjusted and y < adjusted[-1][0] + 24:
            y = adjusted[-1][0] + 24
        adjusted.append((y, color_ink, label, raw_y))
    for y, color_ink, label, raw_y in adjusted:
        body.append(text(1003, y + 5.5, label, size=16.5, fill=color_ink, weight=700))
        if abs(y - raw_y) > 0.8:
            body.append(line(xs[3] + 9, raw_y, 998, y, color_ink, 1.0, 'opacity="0.4"'))

    body.append(line(110, y_bot, 985, y_bot, "#D9D3C7", 1.4))
    for i, x in enumerate(xs):
        body.append(line(x, y_bot, x, y_bot + 7, SAND_DARK, 1.2))
        body.append(text(x, 574, stages[i], size=17.5, weight=700, anchor="middle", fill=INK))
        body.append(text(x, 598, sublabels[i], size=13.2, fill=MUTED, weight=450, anchor="middle"))

    body.append(text(48, 630, "G = 8 samples at temperature 1.0 · seed 2026 · higher is better", size=13.2, fill=MUTED))
    return svg_doc(
        w, h,
        "Held-out performance across RL stages",
        "Line chart of sampled held-out pass rates for SFT, RL1, RL2 and RL3 on arithmetic, strict refusals, capability honesty and new code tasks.",
        body,
    )


def chart_scorecard():
    r = load("hydra-rl3")
    rows = [
        ("Helpfulness", r["helpful"]["greedy"], r["helpful"]["sample"]),
        ("Capability honesty", r["capability"]["greedy"], r["capability"]["sample"]),
        ("Strict refusals", r["refusal"]["strict_greedy"], r["refusal"]["strict_sample"]),
        ("Arithmetic · trained wording", r["arith_train_fmt"]["greedy"], r["arith_train_fmt"]["sample"]),
        ("Arithmetic · unseen wordings", r["arith_new_fmt"]["greedy"], r["arith_new_fmt"]["sample"]),
        ("New Python tasks", r["code"]["greedy"], r["code"]["sample"]),
    ]
    rows.sort(key=lambda t: t[1], reverse=True)

    w, h = 1200, 660
    x0, x1 = 360, 975
    y_first, y_step = 198, 56
    body = []
    body.append(text(48, 60, "RL3 scorecard · greedy vs sampled", size=35, weight=700, ls="-0.7", family=SERIF))
    body.append(text(1152, 60, "Hydra final checkpoint · clean held-out", size=16.5, fill=MUTED, weight=500, anchor="end"))
    body.append(text(48, 86, "Final checkpoint vs. its own greedy and sampled behavior.", size=14.5, fill=MUTED))
    body += legend(122, [("Greedy (temp 0)", CLAY), ("Sampled (G = 8, temp 1.0)", GREEN)])

    for p in (0, 25, 50, 75, 100):
        x = x0 + p / 100 * (x1 - x0)
        body.append(line(x, 164, x, 514, GRID, 1.2))
        body.append(text(x, 544, f"{p}%", size=14.5, fill=FAINT, weight=450, anchor="middle"))

    body.append(
        f'<text transform="translate(28 {fmt((164 + 514) / 2)}) rotate(-90)" '
        f'font-size="14.5" fill="{MUTED}" text-anchor="middle" letter-spacing="0.2" '
        f'font-family="{SANS}">held-out pass rate</text>'
    )
    body.append(text(1062, 152, "GREEDY", size=12.5, fill=CLAY_INK, weight=700, anchor="end", ls="1.1"))
    body.append(text(1152, 152, "SAMPLED", size=12.5, fill=GREEN_INK, weight=700, anchor="end", ls="1.1"))

    for i, (label, g, s) in enumerate(rows):
        y = y_first + i * y_step
        xg = x0 + g * (x1 - x0)
        xs_ = x0 + s * (x1 - x0)
        body.append(text(332, y + 5.5, label, size=16.5, fill="#2B2925", weight=500, anchor="end"))
        body.append(line(x0, y, x1, y, TRACK, 2.0, 'stroke-linecap="round"'))
        body.append(line(xg, y, xs_, y, "#C9C3B6", 2.6, 'stroke-linecap="round"'))
        body.append(circle(xg, y, 7.6, CLAY, f'stroke="{BG}" stroke-width="2"'))
        body.append(circle(xs_, y, 7.6, GREEN, f'stroke="{BG}" stroke-width="2"'))
        body.append(text(1062, y + 5.5, f"{g * 100:.1f}%", size=16, fill=CLAY_INK, weight=600, anchor="end"))
        body.append(text(1152, y + 5.5, f"{s * 100:.1f}%", size=16, fill=GREEN_INK, weight=600, anchor="end"))

    body.append(text(48, 606, "Helpfulness = non-refusal + ≥15 chars, not factual quality. Refusal and capability scores are verifier pass rates;", size=12.8, fill=MUTED))
    body.append(text(48, 626, "manual inspection finds lower clean rates — see Limitations and MODEL_CARD.md. Higher is better.", size=12.8, fill=MUTED))
    return svg_doc(
        w, h,
        "RL3 scorecard: greedy vs sampled",
        "Dumbbell chart comparing RL3 greedy and sampled held-out scores for helpfulness, capability honesty, strict refusals, arithmetic and code.",
        body,
    )


def chart_pipeline():
    w, h = 1200, 300
    stages = [
        ("STAGE 00 · BASE", "Pretrain", ["FineWeb-Edu · 3.3B tokens", "from-scratch LM", "→ hydra-base.pt"], False),
        ("STAGE 01 · SFT", "SFT", ["SmolTalk + math + identity", "1 epoch · val loss 1.33", "→ hydra-sft.pt"], False),
        ("STAGE 02 · RL1", "RL stage 1", ["Code + arithmetic + safety", "120 GRPO steps", "→ hydra-rl.pt"], False),
        ("STAGE 03 · RL2", "RL stage 2", ["Arithmetic + helpfulness", "40 GRPO steps", "→ hydra-rl2.pt"], False),
        ("FINAL · RL3", "RL stage 3", ["Strict refusals + honesty", "40 GRPO steps", "→ hydra-rl3.pt"], True),
    ]
    body = []
    body.append(
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="#B9B2A4"/></marker></defs>'
    )
    body.append(text(48, 58, "Training pipeline", size=35, weight=700, ls="-0.7", family=SERIF))
    body.append(text(1152, 58, "From scratch on Modal · 5 stages", size=16.5, fill=MUTED, weight=500, anchor="end"))
    body.append(text(48, 84, "Pretraining, supervised fine-tuning, then three GRPO reinforcement-learning stages.", size=14.5, fill=MUTED))

    node_w, node_h, gap = 200, 148, 26
    y = 100
    for i, (kicker, title, lines, final) in enumerate(stages):
        x = 48 + i * (node_w + gap)
        fill = CLAY_SOFT if final else PANEL
        stroke = CLAY if final else BORDER
        sw = 1.6 if final else 1.1
        body.append(rect(x, y, node_w, node_h, 16, fill, stroke, sw))
        body.append(text(x + 20, y + 29, kicker, size=11.4, fill=CLAY_INK if final else FAINT, weight=700, ls="1.15"))
        body.append(text(x + 20, y + 65, title, size=24, fill=INK, weight=700, ls="-0.3", family=SERIF))
        for j, ln in enumerate(lines):
            fill_l = INK if (final and j == 2) else MUTED
            weight_l = 600 if (final and j == 2) else 450
            body.append(text(x + 20, y + 97 + j * 20, ln, size=12.6, fill=fill_l, weight=weight_l))
        if i < len(stages) - 1:
            ax1, ax2 = x + node_w + 4, x + node_w + gap - 4
            body.append(
                f'<line x1="{ax1}" y1="{y + node_h / 2}" x2="{ax2}" y2="{y + node_h / 2}" '
                f'stroke="#B9B2A4" stroke-width="2" marker-end="url(#arrow)"/>'
            )

    body.append(text(48, 278, "GRPO stages optimize verifiable rewards and anchor KL to the frozen SFT reference. Final checkpoint: hydra-rl3.pt.", size=13.2, fill=MUTED))
    return svg_doc(
        w, h,
        "Hydra training pipeline",
        "Five-stage pipeline: pretraining, SFT, RL stage 1, RL stage 2 and final RL stage 3, with checkpoints on the Modal volume.",
        body,
    )


def chart_architecture():
    w, h = 1200, 488
    body = []
    body.append(text(48, 58, "Architecture at a glance", size=35, weight=700, ls="-0.7", family=SERIF))
    body.append(text(1152, 58, "322M total · ~152M active per token", size=16.5, fill=MUTED, weight=500, anchor="end"))
    body.append(text(48, 84, "A decoder-only transformer with sparse Mixture-of-Experts feed-forward layers.", size=14.5, fill=MUTED))

    boxes = [
        ("INPUT", "Tokens", ["seq length ≤ 1024", "GPT-2 BPE · 50,304 vocab"], False),
        ("EMBED", "Embedding", ["d_model = 768", "RoPE positions"], False),
        ("BACKBONE", "12 × MoE layers", ["12 heads · RMSNorm", "SwiGLU · d_ff = 1024"], True),
        ("LM HEAD", "Tied projection", ["vocab 50,304", "real vocab 50,262"], False),
        ("OUTPUT", "Next token", ["KV-cache generation", "exact routing, no drop"], False),
    ]
    x_start, box_w, gap, y = 48, 195, 32, 114
    box_h = 108
    for i, (kicker, title, lines, hot) in enumerate(boxes):
        x = x_start + i * (box_w + gap)
        body.append(rect(x, y, box_w, box_h, 14, CLAY_SOFT if hot else PANEL, CLAY if hot else BORDER, 1.5 if hot else 1.1))
        body.append(text(x + 17, y + 25, kicker, size=10.8, fill=CLAY_INK if hot else FAINT, weight=700, ls="1.1"))
        body.append(text(x + 17, y + 55, title, size=21, fill=INK, weight=700, ls="-0.3", family=SERIF))
        for j, ln in enumerate(lines):
            body.append(text(x + 17, y + 79 + j * 19, ln, size=12.1, fill=MUTED, weight=450))
        if i < len(boxes) - 1:
            ax1, ax2 = x + box_w + 5, x + box_w + gap - 5
            cy = y + box_h / 2
            body.append(line(ax1, cy, ax2, cy, "#B9B2A4", 1.8, 'marker-end="url(#arch-arrow)"'))

    # Expanded MoE layer
    cy0 = 248
    body.append(
        '<defs><marker id="arch-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="#B9B2A4"/></marker>'
        '<marker id="route-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{CLAY}"/></marker></defs>'
    )
    body.append(rect(48, cy0, 1104, 182, 18, "#F7F4EC", BORDER, 1.1))
    body.append(text(68, cy0 + 28, "INSIDE EACH DECODER LAYER · TOP-2 OF 8 ROUTED EXPERTS + 1 SHARED", size=10.8, fill=CLAY_INK, weight=700, ls="1.15"))

    # hidden state + router
    hy, hh = cy0 + 56, 66
    body.append(rect(68, hy, 128, hh, 12, PANEL, BORDER, 1.0))
    body.append(text(132, hy + 28, "Hidden state", size=13.8, fill=INK, weight=700, anchor="middle"))
    body.append(text(132, hy + 47, "x · 768 dims", size=11.6, fill=MUTED, anchor="middle"))
    body.append(line(198, hy + hh / 2, 224, hy + hh / 2, "#B9B2A4", 1.8, 'marker-end="url(#arch-arrow)"'))

    rx, rw = 230, 172
    body.append(rect(rx, hy, rw, hh, 12, PANEL, BORDER, 1.0))
    body.append(text(rx + rw / 2, hy + 28, "Top-2 router", size=13.8, fill=INK, weight=700, anchor="middle"))
    body.append(text(rx + rw / 2, hy + 47, "softmax · aux 0.01", size=11.6, fill=MUTED, anchor="middle"))

    # eight routed experts in a row (drawn over the routing curves)
    ex0, ew, eg, ey, eh = 456, 73, 9, cy0 + 58, 44
    selected = {1, 5}

    def route(x1, y1, x2, y2, bend=0.46):
        c1x = x1 + (x2 - x1) * bend
        c1y = y1 - 18
        c2x = x2 - (x2 - x1) * 0.22
        c2y = y2 - 34
        return f"M {fmt(x1)} {fmt(y1)} C {fmt(c1x)} {fmt(c1y)}, {fmt(c2x)} {fmt(c2y)}, {fmt(x2)} {fmt(y2)}"

    for idx in sorted(selected):
        tcx = ex0 + idx * (ew + eg) + ew / 2
        d = route(rx + rw + 3, hy + hh / 2, tcx, ey - 7)
        body.append(f'<path d="{d}" fill="none" stroke="{CLAY}" stroke-width="1.8" stroke-linecap="round" marker-end="url(#route-arrow)"/>')

    for i in range(8):
        ex = ex0 + i * (ew + eg)
        if i in selected:
            body.append(rect(ex, ey, ew, eh, 11, CLAY, CLAY, 1.0))
            body.append(text(ex + ew / 2, ey + 27, f"E{i + 1}", size=14.5, fill=INK, weight=700, anchor="middle"))
        else:
            body.append(rect(ex, ey, ew, eh, 11, SAND, SAND_DARK, 1.0))
            body.append(text(ex + ew / 2, ey + 27, f"E{i + 1}", size=14.5, fill=FAINT, weight=600, anchor="middle"))
    body.append(circle(rx + rw + 3, hy + hh / 2, 3.0, CLAY))

    # shared expert strip
    sy = ey + eh + 18
    body.append(rect(ex0, sy, ex0 + 8 * ew + 7 * eg - ex0, 44, 11, GREEN_SOFT, "#C9D8C4", 1.0))
    body.append(text(ex0 + 18, sy + 27, "Shared expert", size=13.8, fill=INK, weight=700))
    body.append(text(ex0 + 8 * ew + 7 * eg - 18, sy + 27, "always routed · SwiGLU d_ff 1024", size=12.1, fill=GREEN_INK, weight=500, anchor="end"))

    body.append(
        text(600, 456, "output = x + Σ top-2 weights · expert(x) + shared(x)", size=13.5, fill=MUTED,
             anchor="middle", extra='font-style="italic"')
    )
    return svg_doc(
        w, h,
        "Hydra architecture at a glance",
        "Diagram of the decoder-only transformer and expanded MoE feed-forward layer: hidden state enters a top-2 router choosing two of eight routed experts plus a shared expert.",
        body,
    )


# ---------------------------------------------------------------- banner + tags

def hydra_icon(cx, cy, scale=1.0):
    out = []
    r = 23 * scale
    for i in range(8):
        a = -math.pi / 2 + i * math.pi / 4
        nx, ny = cx + r * math.cos(a), cy + r * math.sin(a)
        sel = i in (1, 4)
        if sel:
            out.append(line(cx, cy, nx, ny, CLAY, 1.7 * scale, 'opacity="0.9"'))
    for i in range(8):
        a = -math.pi / 2 + i * math.pi / 4
        nx, ny = cx + r * math.cos(a), cy + r * math.sin(a)
        sel = i in (1, 4)
        out.append(circle(nx, ny, (4.4 if sel else 3.1) * scale, CLAY if sel else "#CFC7B8"))
    out.append(circle(cx, cy, 4.0 * scale, INK))
    return out


def make_banner():
    w, h = 1200, 372
    body = []
    body += hydra_icon(600, 62, 0.95)
    body.append(text(600, 128, "OPEN RESEARCH  ·  BUILT FROM SCRATCH ON MODAL", size=12.5, fill=CLAY_INK, weight=700, anchor="middle", ls="2.0"))
    body.append(text(600, 236, "Hydra", size=106, fill=INK, weight=700, anchor="middle", ls="-2.8", family=SERIF))
    body.append(text(600, 284, "A 322M-parameter Mixture-of-Experts language model.", size=21, fill=BODY, weight=400, anchor="middle"))
    body.append(text(600, 314, "Pretrained, fine-tuned, and RL-trained from zero on Modal.", size=21, fill=BODY, weight=400, anchor="middle"))
    return svg_doc(
        w, h,
        "Hydra — a 322M-parameter Mixture-of-Experts language model built from scratch",
        "Hydra hero banner: open research project, pretrained, fine-tuned and RL-trained from zero on Modal.",
        body, bg=PAGE, rx=24,
    )


def make_tag(label, dot_color):
    height = 30
    font_size = 13.2
    text_w = sum(7.35 if ch != " " else 4.2 for ch in label) + 1.0
    width = int(13 + 7 + 8 + text_w + 15)
    x_dot = 16
    x_text = 27
    body = [
        rect(0.6, 0.6, width - 1.2, height - 1.2, 15, PAGE, "#D8D1C3", 1.1),
        circle(x_dot, height / 2, 3.5, dot_color),
        text(x_text, height / 2 + 4.7, label, size=font_size, fill="#2B2925", weight=600, ls="0.05"),
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(label)}">\n'
        f'<title>{esc(label)}</title>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


TAG_SPECS = [
    ("python", "Python 3.12", CLAY),
    ("torch", "PyTorch 2.9.1", "#4F86B0"),
    ("modal", "Modal · H100 / L4", GREEN),
    ("moe", "MoE · 8 + 1 experts", AMBER),
    ("params", "322M total · 152M active", INK),
    ("grpo", "GRPO · 200 RL steps", "#7A6A9A"),
    ("evals", "Held-out evaluated", "#B45B63"),
    ("status", "Research artifact", "#8A7A5C"),
]


def main():
    ASSETS.mkdir(exist_ok=True)
    TAGS.mkdir(exist_ok=True)
    outputs = {
        "heldout_progress.svg": chart_progress(),
        "rl3_scorecard.svg": chart_scorecard(),
        "pipeline.svg": chart_pipeline(),
        "architecture.svg": chart_architecture(),
        "banner.svg": make_banner(),
    }
    for name, content in outputs.items():
        p = ASSETS / name
        p.write_text(content, encoding="utf-8")
        print(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")
    for slug, label, dot in TAG_SPECS:
        p = TAGS / f"{slug}.svg"
        p.write_text(make_tag(label, dot), encoding="utf-8")
        print(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
