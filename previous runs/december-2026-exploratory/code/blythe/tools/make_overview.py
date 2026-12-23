import argparse
import base64
import csv
import html
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))




FALLBACK = {
    "memory.csv": [
        ["model", "seq", "method", "reserved l40", "peak alloc l40", "reserved A800 (paper)"],
        ["opt-1.3b", "4K", "LoRA", "12.8", "12.7", "12.8"], ["opt-1.3b", "4K", "LongLoRA", "13.5", "13.5", "13.5"],
        ["opt-1.3b", "4K", "Jenga", "9.0", "8.8", "9.0"], ["opt-1.3b", "4K", "LoRA/Jenga ratio", "1.41x", "", "1.41x"],
        ["opt-1.3b", "8K", "LoRA", "23.0", "22.9", "23.0"], ["opt-1.3b", "8K", "LongLoRA", "24.5", "24.4", "24.5"],
        ["opt-1.3b", "8K", "Jenga", "15.0", "15.0", "15.0"], ["opt-1.3b", "8K", "LoRA/Jenga ratio", "1.53x", "", "1.53x"],
        ["llama2", "4K", "LoRA", "42.0", "41.7", "42.0"], ["llama2", "4K", "LongLoRA", "OOM", "-", "44.0"],
        ["llama2", "4K", "Jenga", "28.1", "27.8", "28.1"], ["llama2", "4K", "LoRA/Jenga ratio", "1.50x", "", "1.50x"],
        ["llama2", "8K", "LoRA", "OOM", "-", "71.4"], ["llama2", "8K", "LongLoRA", "OOM", "-", "75.3"],
        ["llama2", "8K", "Jenga", "43.5", "42.9", "43.5"], ["llama2", "8K", "LoRA/Jenga ratio", "-", "", "1.64x"],
    ],
    "step_time.csv": [
        ["model", "method", "ms/step l40", "n steps", "ms/step A40 (paper)"],
        ["opt-1.3b", "LoRA", "279 ± 1", "", "457"], ["opt-1.3b", "LongLoRA", "262 ± 1", "", "476"],
        ["opt-1.3b", "Jenga", "257 ± 1", "", "445"], ["opt-1.3b", "speedup LoRA/Jenga", "1.08x", "", "1.03x"],
        ["llama2", "LoRA", "1234 ± 4", "", "1727"], ["llama2", "LongLoRA", "OOM", "", "1768"],
        ["llama2", "Jenga", "1103 ± 3", "", "1593"], ["llama2", "speedup LoRA/Jenga", "1.12x", "", "1.08x"],
    ],
    "ppl_llama2.csv": [
        ["adapter", "PPL l40 (subset)", "PPL paper (full)"],
        ["lora", "5.830", "6.951"], ["jenga", "5.964", "7.114"],
    ],
    "novelty_memory.csv": [
        ["seq", "rule", "reserved GiB", "peak alloc GiB", "kept", "vs fixed"],
        ["4K", "fixed", "28.1", "27.8", "0.391", "-"], ["4K", "gradual", "28.1", "27.8", "0.396", "-0.0"],
        ["4K", "linear", "27.9", "27.8", "0.392", "-0.1"], ["4K", "adaptive", "28.3", "28.1", "0.440", "+0.2"],
        ["8K", "fixed", "43.5", "42.9", "0.398", "-"], ["8K", "gradual", "43.4", "42.9", "0.399", "-0.1"],
        ["8K", "linear", "43.3", "42.9", "0.396", "-0.2"], ["8K", "adaptive", "43.9", "43.5", "0.442", "+0.4"],
    ],
    "novelty_ppl.csv": [
        ["run", "PPL", "last train loss", "ms/step", "peak reserved GiB"],
        ["fixed", "6.452", "2.093", "3738", "17.3"], ["adaptive", "6.288", "1.983", "3834", "17.3"],
    ],

    "novelty_predictor.csv": [
        ["predictor", "JENGA_PRED", "recall@0.4", "SmoothL1", "params (M)", "best possible coverage @0.4"],
        ["authors-predictor", "base", "0.381", "0.0468", "34.4", "0.464"],
        ["predictor-base", "base", "0.391", "0.7228", "178.2", "0.464"],
        ["predictor-pool", "pool", "0.342", "0.0050", "109.9", "0.464"],
        ["predictor-headw", "headw", "0.390", "0.7228", "178.2", "0.464"],
        ["predictor-base-fix", "base", "0.42", "-", "-", "-"],
        ["predictor-pool-fix", "pool", "0.47", "-", "-", "-"],
        ["predictor-headw-fix", "headw", "0.47", "-", "-", "-"],
    ],
}

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
L40_USABLE = 46.0
MODEL_NAME = {"opt-1.3b": "OPT-1.3B", "llama2": "Llama-2-7B"}


def esc(s):
    return html.escape(str(s))


def num(s):
    """'12.8' -> 12.8, '1.08x' -> 1.08, '279 ± 1' -> 279.0, 'OOM'/'-' -> None."""
    m = re.match(r"\s*([+-]?\d+(?:\.\d+)?)", str(s).replace("−", "-"))
    return float(m.group(1)) if m else None


class Data:
    def __init__(self, folder):
        self.folder, self.fallback_used = folder, []

    def get(self, name):
        path = os.path.join(self.folder, name)
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            return rows[0], rows[1:], False
        self.fallback_used.append(name)
        return FALLBACK[name][0], FALLBACK[name][1:], True



SVG_OPEN = '<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg" font-family="DejaVu Sans, Arial, sans-serif">'


def bar_up(x, top, bw, bottom, color, r=4):
    return (f'<path d="M{x:.1f},{bottom} V{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} H{x + bw - r:.1f} '
            f'Q{x + bw:.1f},{top:.1f} {x + bw:.1f},{top + r:.1f} V{bottom}Z" fill="{color}"/>')


def bar_right(left, yy, w, bh, color, r=4):
    r = min(r, w / 2)
    return (f'<path d="M{left},{yy:.1f} H{left + w - r:.1f} Q{left + w:.1f},{yy:.1f} {left + w:.1f},{yy + r:.1f} '
            f'V{yy + bh - r:.1f} Q{left + w:.1f},{yy + bh:.1f} {left + w - r:.1f},{yy + bh:.1f} H{left}Z" fill="{color}"/>')


def legend(items, x, y, dashed_label=None):
    s = []
    for name, c in items:
        s.append(f'<rect x="{x}" y="{y}" width="10" height="10" rx="2" fill="{c}"/>'
                 f'<text x="{x + 14}" y="{y + 9}" font-size="10.5" fill="{INK}">{esc(name)}</text>')
        x += 14 + 6.5 * len(name) + 26
    if dashed_label:
        s.append(f'<rect x="{x}" y="{y}" width="10" height="10" fill="none" stroke="{INK2}" stroke-dasharray="3 2"/>'
                 f'<text x="{x + 14}" y="{y + 9}" font-size="10.5" fill="{INK}">{esc(dashed_label)}</text>')
    return "".join(s)


def grouped_columns(groups, methods, ymax, ylabel, cap=None, W=660, H=300):
    """groups: [(label, [value or None, ...])]; None = out of memory."""
    L, R, T, B = 46, 10, 20, 46
    pw, ph = W - L - R, H - T - B
    y = lambda v: T + ph - v / ymax * ph
    s = [SVG_OPEN.format(w=W, h=H)]
    step = 10 if ymax > 20 else 5
    for v in range(0, int(ymax) + 1, step):
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>'
                 f'<text x="{L - 6}" y="{y(v) + 4:.1f}" font-size="10" fill="{INK2}" text-anchor="end">{v}</text>')
    if cap:
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{y(cap[0]):.1f}" y2="{y(cap[0]):.1f}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="5 4"/>'
                 f'<text x="{L + 4}" y="{y(cap[0]) - 5:.1f}" font-size="10" fill="{INK}">{esc(cap[1])}</text>')
    s.append(f'<text x="12" y="{T + ph / 2}" font-size="10" fill="{INK2}" transform="rotate(-90 12 {T + ph / 2})" text-anchor="middle">{esc(ylabel)}</text>')
    gw, bw, gap = pw / max(len(groups), 1), 30, 2
    for gi, (name, vals) in enumerate(groups):
        cx = L + gw * gi + gw / 2
        x0 = cx - (len(methods) * bw + (len(methods) - 1) * gap) / 2
        for mi, v in enumerate(vals):
            x = x0 + mi * (bw + gap)
            if v is None:
                top = y(cap[0]) if cap else T
                s.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw}" height="{T + ph - top:.1f}" fill="none" '
                         f'stroke="{methods[mi][1]}" stroke-width="1.2" stroke-dasharray="3 3"/>')
                s.append(f'<text x="{x + bw / 2:.1f}" y="{y(ymax * 0.4):.1f}" font-size="10" font-weight="bold" fill="{INK}" '
                         f'text-anchor="middle" transform="rotate(-90 {x + bw / 2:.1f} {y(ymax * 0.4):.1f})">OOM</text>')
            else:
                s.append(bar_up(x, y(v), bw, T + ph, methods[mi][1]))
                s.append(f'<text x="{x + bw / 2:.1f}" y="{y(v) - 4:.1f}" font-size="9.5" fill="{INK}" text-anchor="middle">{v:.1f}</text>')
        s.append(f'<text x="{cx:.1f}" y="{T + ph + 16}" font-size="11" fill="{INK}" text-anchor="middle">{esc(name)}</text>')
    s.append(f'<line x1="{L}" x2="{W - R}" y1="{T + ph}" y2="{T + ph}" stroke="{INK2}"/>')
    s.append(legend(methods, L, H - 14, "OOM on L40" if cap else None))
    s.append("</svg>")
    return "".join(s)


def hbars(rows, series, xmax, ticks, xlabel, fmt, tfmt=None, ref=None, W=660, rowh=40):
    """rows: [(label, [value or None per series])]."""
    tfmt = tfmt or fmt
    L, R, T = 160, 40, 24
    H = T + rowh * len(rows) + 50
    pw = W - L - R
    x = lambda v: L + (v / xmax) * pw
    base = T + rowh * len(rows)
    s = [SVG_OPEN.format(w=W, h=H)]
    for t in ticks:
        s.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{T}" y2="{base}" stroke="{GRID}"/>'
                 f'<text x="{x(t):.1f}" y="{base + 14}" font-size="10" fill="{INK2}" text-anchor="middle">{tfmt(t)}</text>')
    s.append(f'<text x="{L + pw / 2:.1f}" y="{base + 28}" font-size="10" fill="{INK2}" text-anchor="middle">{esc(xlabel)}</text>')
    n = len(series)
    bh = 13 if n > 1 else 16
    for ri, (label, vals) in enumerate(rows):
        yc = T + rowh * ri + rowh / 2
        s.append(f'<text x="{L - 8}" y="{yc + 4:.1f}" font-size="11" fill="{INK}" text-anchor="end">{esc(label)}</text>')
        for si, v in enumerate(vals):
            if v is None:
                continue
            yy = yc - (n * bh + (n - 1) * 2) / 2 + si * (bh + 2)
            s.append(bar_right(L, yy, max(x(v) - L, 1), bh, series[si][1]))
            s.append(f'<text x="{x(v) + 4:.1f}" y="{yy + bh / 2 + 3.5:.1f}" font-size="9.5" fill="{INK}">{fmt(v)}</text>')
    if ref is not None:
        s.append(f'<line x1="{x(ref[0]):.1f}" x2="{x(ref[0]):.1f}" y1="{T - 10}" y2="{base}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="5 4"/>'
                 f'<text x="{x(ref[0]):.1f}" y="{T - 13}" font-size="9.5" fill="{INK}" text-anchor="middle">{esc(ref[1])}</text>')
    s.append(f'<line x1="{L}" x2="{L}" y1="{T}" y2="{base}" stroke="{INK2}"/>')
    if n > 1 or series[0][0]:
        s.append(legend(series, L, H - 12))
    s.append("</svg>")
    return "".join(s)



def table(head, rows):
    h = "".join(f"<th>{esc(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def fa(text, cls=""):
    return f'<p class="fa {cls}" dir="rtl">{text}</p>'


def source_note(name, fb):
    if fb:
        return f'<p class="src"><span class="flag">from report, not from CSV: blythe/results/{name} not found</span></p>'
    return f'<p class="src">source: blythe/results/{name}</p>'


def font_css():
    out = []
    for w in (400, 700):
        p = os.path.join(HERE, "fonts", f"vazirmatn-arabic-{w}-normal.woff2")
        if os.path.exists(p):
            b64 = base64.b64encode(open(p, "rb").read()).decode()
            out.append("@font-face{font-family:Vazirmatn;font-weight:%d;src:url(data:font/woff2;base64,%s) format('woff2');"
                       "unicode-range:U+0600-06FF,U+200C-200F,U+FB50-FDFF,U+FE70-FEFF;}" % (w, b64))
    return "".join(out)


CSS = """
@page { size: A4; margin: 14mm 13mm; }
body { font-family: 'DejaVu Sans', Arial, sans-serif; color:#191919; font-size: 10pt; line-height:1.4; max-width: 190mm; margin: auto; }
.fa, .fa * { font-family: Vazirmatn, Tahoma, 'DejaVu Sans', sans-serif; }
p.fa { text-align: right; margin: 4px 0 8px; font-size: 10.5pt; line-height: 1.75; }
h1 { font-size: 19pt; margin: 0 0 2px; }
h2 { font-size: 13.5pt; margin: 18px 0 4px; border-bottom: 2px solid #257de0; padding-bottom: 3px; break-after: avoid; }
h3 { font-size: 11pt; margin: 12px 0 4px; break-after: avoid; }
.sub { color:#666; font-size: 9.5pt; margin-bottom: 8px; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 4px; font-size: 9pt; break-inside: avoid; }
th { background:#f1f4f8; text-align:left; padding: 4px 6px; border-bottom: 1px solid #bbb; }
td { padding: 3px 6px; border-bottom: 1px solid #e6e6e6; vertical-align: top; }
.flag { background:#fff2cc; padding: 0 3px; border-radius: 3px; font-size: 8.5pt; }
.src { font-size: 8pt; color:#888; margin: 0 0 6px; }
.box { border:1px solid #d0d7e2; background:#f7f9fc; border-radius:6px; padding:6px 10px; margin:8px 0; break-inside: avoid; }
.warn { border-color:#e8c46b; background:#fffaeb; }
figure { margin: 6px 0 4px; break-inside: avoid; }
figcaption { font-size: 8.5pt; color:#666; }
.key td:first-child { white-space: nowrap; font-weight: bold; }
.note { font-size:8.5pt; color:#666; }
[dir=rtl] th { text-align:right; }
"""



def sec_memory(D, head):
    _, rows, fb = D.get("memory.csv")
    by = {(r[0], r[1], r[2]): r for r in rows}
    methods = [("LoRA", BLUE), ("LongLoRA", ORANGE), ("Jenga", AQUA)]
    groups, trows = [], []
    for model in ["opt-1.3b", "llama2"]:
        for seq in ["4K", "8K"]:
            vals, ours, paper = [], [], []
            for m, _ in methods:
                r = by.get((model, seq, m))
                if not r:
                    vals.append(None); ours.append("-"); paper.append("-"); continue
                vals.append(num(r[3])); ours.append(f"<b>{esc(r[3])}</b>" if m == "Jenga" else esc(r[3]))
                paper.append(esc(r[5]))
            if any(by.get((model, seq, m)) for m, _ in methods):
                groups.append((f"{MODEL_NAME[model]} {seq}", vals))
                ratio = by.get((model, seq, "LoRA/Jenga ratio"))
                trows.append([MODEL_NAME[model], seq, " / ".join(ours), " / ".join(paper),
                              esc(ratio[3]) if ratio else "-", esc(ratio[5]) if ratio else "-"])
    fits_only_jenga = [g for g, v in groups if v[-1] is not None and all(x is None for x in v[:-1])]
    if fits_only_jenga:
        head["Memory"] = (f"L40 numbers vs the paper's A800 log: see table 1a. In {', '.join(fits_only_jenga)} "
                          "only <b>Jenga</b> fits on one L40; LoRA and LongLoRA run out of memory.")
    ymax = max([v for _, vs in groups for v in vs if v is not None] + [L40_USABLE]) * 1.08
    return (f"<h3>1a. GPU memory, 4 training steps (jobs 02 + 03), GiB reserved</h3>"
            f"<figure>{grouped_columns(groups, methods, ymax, 'Reserved GiB (L40)', cap=(L40_USABLE, 'L40 usable ≈ 46 GB'))}"
            "<figcaption>Bars: our L40 runs. Paper values (authors' A800 80 GB) are in the table; "
            "where they exceed 46 GB the L40 runs out of memory.</figcaption></figure>"
            + table(["Model", "Seq", "L40 reserved: LoRA / LongLoRA / Jenga", "A800 (paper): LoRA / LongLoRA / Jenga",
                     "Saving LoRA÷Jenga (ours)", "Saving (paper)"], trows)
            + source_note("memory.csv", fb)
            + fa("مصرف حافظه‌ی PyTorch برای مدل، طول و batch یکسان تقریباً قطعی است، پس انتظار داریم اعداد L40 با لاگ مقاله (A800) یکی باشند. "
                 "یافته‌ی اصلی: Llama-2-7B با طول 8K فقط با Jenga روی یک L40 جا می‌شود."))


def sec_time(D, head):
    _, rows, fb = D.get("step_time.csv")
    speed, trows = [], []
    for r in rows:
        model, method = r[0], r[1]
        if method.startswith("speedup"):
            ours, paper = num(r[2]), num(r[4])
            speed.append((f"{MODEL_NAME.get(model, model)}, 4K", [ours, paper]))
            trows.append([MODEL_NAME.get(model, model), "speed-up LoRA/Jenga", f"<b>{esc(r[2])}</b>", esc(r[4])])
        else:
            b = method == "Jenga"
            trows.append([MODEL_NAME.get(model, model), f"<b>{method}</b>" if b else method,
                          f"<b>{esc(r[2])}</b>" if b else esc(r[2]), esc(r[4])])
    if speed:
        head["Speed"] = "Jenga vs LoRA speed-up: " + "; ".join(
            f"{n.split(',')[0]} {o:.2f}× on L40 vs {p:.2f}× in the paper (A40)" for n, (o, p) in speed if o and p)
    xmax = max([v for _, vs in speed for v in vs if v] + [1.0]) * 1.1
    ticks = [round(i * 0.2, 1) for i in range(int(xmax / 0.2) + 1)]
    return (f"<h3>1b. Time per fine-tuning step at 4K (job 04)</h3>"
            f"<figure>{hbars(speed, [('L40 (ours)', BLUE), ('A40 (paper, authors’ GPU)', ORANGE)], xmax, ticks, 'Speed-up = ms/step LoRA ÷ ms/step Jenga (1.0 = same speed)', lambda v: f'{v:.2f}×', lambda v: f'{v:g}', ref=(1.0, 'no speed-up'))}"
            "<figcaption>Absolute ms/step are not comparable across GPUs (L40 is faster than A40); the ratio is.</figcaption></figure>"
            + table(["Model", "Method", "ms/step L40 (ours)", "ms/step A40 (paper)"], trows)
            + source_note("step_time.csv", fb)
            + fa("برای سرعت «نسبت» افزایش سرعت را مقایسه می‌کنیم، نه میلی‌ثانیه‌ی مطلق را، چون A40 کارت نویسندگان بوده و ما روی L40 اجرا کرده‌ایم."))


def sec_ppl_repro(D, head):
    _, rows, fb = D.get("ppl_llama2.csv")
    v = {r[0].lower(): (num(r[1]), num(r[2])) for r in rows}
    trows = [[a.capitalize() if a == "jenga" else "LoRA", f"{o:.3f}" if o else "-", f"{p:.3f}" if p else "-"]
             for a, (o, p) in v.items()]
    if "lora" in v and "jenga" in v and all(v["lora"]) and all(v["jenga"]):
        (lo, lp), (jo, jp) = v["lora"], v["jenga"]
        trows.append(["Jenga − LoRA", f"{jo - lo:+.3f} (<b>{(jo / lo - 1) * 100:+.1f}%</b>)",
                      f"{jp - lp:+.3f} (<b>{(jp / lp - 1) * 100:+.1f}%</b>)"])
        head["Quality"] = (f"Jenga's PPL is {(jo / lo - 1) * 100:+.1f}% over LoRA on our 2M-token subset, "
                           f"{(jp / lp - 1) * 100:+.1f}% in the paper's full test set.")
    return ("<h3>1c. Perplexity, Llama-2-7B, PG19, 8K context (job 06)</h3>"
            + table(["Adapter", "PPL, L40 (2M-token subset)", "PPL, paper (full test set)"], trows)
            + source_note("ppl_llama2.csv", fb)
            + fa("آداپترهای خود نویسندگان روی ۲ میلیون توکن اول فایل تست PG19 ارزیابی شده‌اند؛ مقاله کل فایل را استفاده کرده است. "
                 "پس اعداد مطلق فرق دارند و مقایسه‌ی درست، فاصله‌ی نسبی Jenga و LoRA است."))


def sec_rules_memory(D, head):
    hdr, rows, fb = D.get("novelty_memory.csv")
    return ("<h3>2a. Memory per rule, Llama-2-7B (job 08)</h3>"
            + table(["Seq", "Rule", "Reserved GiB", "Peak alloc GiB", "Kept share", "vs fixed (GiB)"],
                    [[esc(c) for c in r] for r in rows])
            + source_note("novelty_memory.csv", fb)
            + fa("fixed همان Jenga اصلی است و باید دقیقاً اعداد بازتولید را بدهد؛ یعنی کد جدید بدون سوئیچ رفتار اصلی را تغییر نمی‌دهد. "
                 "ستون Kept سهم بلاک‌های نگه‌داشته‌شده در لایه‌های ۱۵ تا ۳۰ است."))


def sec_job11(D, head):
    _, rows, fb = D.get("novelty_ppl.csv")
    runs = {r[0]: r for r in rows}
    order = sorted(runs, key=lambda k: (k.split("-")[0] != "fixed", k))
    color = {"fixed": BLUE, "adaptive": AQUA, "gradual": ORANGE, "linear": VIOLET}
    chart_rows = [(k, [num(runs[k][1])]) for k in order if num(runs[k][1])]
    ref = num(runs["fixed"][1]) if "fixed" in runs else None
    trows = []
    for k in order:
        p = num(runs[k][1])
        d = f" ({(p / ref - 1) * 100:+.1f}% vs fixed)" if (p and ref and k != "fixed") else ""
        trows.append([f"<b>{esc(k)}</b>", f"{esc(runs[k][1])}{d}"] + [esc(c) for c in runs[k][2:]])
    if ref and "adaptive" in runs and num(runs["adaptive"][1]):
        a = num(runs["adaptive"][1])
        head["Novelty: adaptive"] = f"PPL {ref:.3f} → <b>{a:.3f}</b> ({(a / ref - 1) * 100:+.1f}%) after a 400-step 8K fine-tune (default seed)."
    xmax = (max(v[0] for _, v in chart_rows) * 1.1) if chart_rows else 1
    ticks = list(range(0, int(xmax) + 1))
    chart = "".join([hbars(chart_rows, [("", BLUE)], xmax, ticks,
                           "Perplexity on PG19 2M-token subset, 8K (lower is better)",
                           lambda v: f"{v:.3f}", lambda v: str(v), rowh=30)]) if chart_rows else ""

    extra = [k for k in runs if "-seed" in k or "-s0" in k]
    if extra:
        rob = fa("اجراهای با seed دیگر (‎-seedN‎) و fixed با بودجه‌ی برابر (‎-s0.45‎) در جدول بالا آمده‌اند. "
                 "اختلاف fixed و adaptive را با اختلاف بین seedها (نویز) مقایسه کنید.")
    else:
        rob = ('<div class="box warn">'
               + table(["Check", "Result as reported in chat (not in CSV)"], [
                   ["Second seed (SEED=1), fixed vs adaptive", "adaptive still better by about 0.16–0.22 PPL; seed-to-seed noise about 0.02–0.04"],
                   ["Equal budget: fixed with JENGA_SPARSE=0.45 (≈0.445 kept)", "adaptive still about 0.08 PPL better"]])
               + fa("این اجراها در novelty_ppl.csv پیدا نشدند. اگر روی Blythe اجرا شده‌اند، summarize.py all را دوباره اجرا کنید تا اعداد دقیق جایگزین شوند.")
               + "</div>")
    return ("<h3>2b. Perplexity after a 400-step 8K fine-tune (job 11)</h3>"
            + (f"<figure>{chart}<figcaption>Bars start at zero. Run names: rule[-s&lt;JENGA_SPARSE&gt;][-seed&lt;SEED&gt;][-&lt;predictor&gt;]; "
               "no suffix = default share 0.4, seed 42 and the authors' predictor; a predictor suffix (e.g. "
               "-llama2-4096-predictor-pool, or -fix for the corrected ones) = fine-tuned with OUR predictor from job 10. A ~ train time = steps × ms/step (older runs).</figcaption></figure>" if chart else "")
            + table((["Run", "Val. PPL", "Last logged loss", "ms/step", "Train time (min)", "Peak reserved GiB*", "Predictor"]
                     if trows and len(trows[0]) >= 7 else ["Run", "Val. PPL", "Last logged loss", "ms/step", "Peak reserved GiB*"]), trows)
            + '<p class="note">* with gradient checkpointing (job 11 setting), so not comparable to job 08 memory.</p>'
            + source_note("novelty_ppl.csv", fb)
            + "<h3>2c. Robustness: second seed and equal budget</h3>" + rob)


def sec_predictors(D, head):
    _, rows, fb = D.get("novelty_predictor.csv")
    rec = {r[0]: num(r[2]) for r in rows}
    oracle = next((num(r[5]) for r in rows if r[0] == "authors-predictor" and num(r[5])), None)
    pairs = [("authors-predictor", "authors' predictor")] + [(f"predictor-{m}", f"our {m}" + {"pool": " (P1)", "headw": " (P2)"}.get(m, ""))
                                                             for m in ["base", "pool", "headw"]]
    chart_rows, trows = [], []
    for key, label in pairs:
        before, after = rec.get(key), rec.get(key + "-fix")
        if before is None and after is None:
            continue
        chart_rows.append((label, [before, after]))
        trows.append([label, f"{before:.3f}" if before is not None else "-", f"{after:.3f}" if after is not None else "-",
                      f"{after - before:+.3f}" if (before is not None and after is not None) else "-"])
    trows.append(["random selection", "0.400", "0.400", "reference"])
    afters = [v[1] for _, v in chart_rows if v[1] is not None]
    if afters:
        head["Novelty: predictor fix"] = (f"After fixing predictor training, recall@0.4 is {min(afters):.2f}–{max(afters):.2f} "
                                          "(random selection = 0.40).")
    xmax = max([v for _, vs in chart_rows for v in vs if v] + [0.5]) * 1.05
    ticks = [round(i * 0.1, 1) for i in range(int(xmax / 0.1) + 1)]
    after_label = "after bug fix (-fix)" + (" — from screenshot" if fb else "")
    out = ("<h2>3. Novelty: predictor quality before and after the training bug fix</h2>"
           + fa("دو باگ در آموزش پردیکتور پیدا شد: (۱) بعد از pruning، optimizer هنوز پارامترهای قدیمی را نگه می‌داشت، پس لایه‌های prune‌شده دیگر آموزش نمی‌دیدند؛ "
                "(۲) آموزش کاملاً در bf16 بود و آپدیت‌های کوچک گرد می‌شدند (به همین دلیل head_w از ۱ تکان نمی‌خورد). "
                "پردیکتور نویسندگان هم با همین کد آموزش دیده است.")
           + f"<figure>{hbars(chart_rows, [('before bug fix (job 10)', ORANGE), (after_label, BLUE)], xmax, ticks, 'recall@0.4 (higher is better)', lambda v: f'{v:.2f}', lambda v: f'{v:g}', ref=(0.40, 'random selection = 0.40'))}"
           "<figcaption>recall@0.4 on 16 PG19 pieces of 4K tokens, layers 15–30.</figcaption></figure>"
           + table(["Predictor", "recall@0.4 before fix", "recall@0.4 after fix", "Change"], trows)
           + source_note("novelty_predictor.csv", fb))
    if fb:
        out += ('<div class="box warn">' + fa("اعداد «بعد از رفع باگ» در این حالت از یک اسکرین‌شات آمده‌اند. با اجرای summarize.py all روی Blythe، "
                                              "اعداد دقیق از novelty_predictor.csv خوانده می‌شوند.") + "</div>")
    out += ('<div class="box"><b>Limitation: coverage metric (job 09)</b>'
            + fa("معیار «پوشش توجه واقعی» که خودمان در جاب ۰۹ تعریف کردیم تقریباً صاف است"
                 + (f": حتی انتخاب بهینه (oracle) با ۴۰٪ بلاک فقط {oracle:.3f} را پوشش می‌دهد، در برابر 0.40 برای انتخاب تصادفی" if oracle else "")
                 + ". برای همه‌ی قانون‌ها پوشش تقریباً برابر سهم نگه‌داشته است، پس این معیار قانون‌ها را رتبه‌بندی نمی‌کند و فقط به‌عنوان محدودیت ذکر می‌شود؛ "
                 "مقایسه‌ی اصلی قانون‌ها با PPL (بخش 2b) است.") + "</div>")
    return out


def _csv_or_none(D, name):
    """New CSVs (final runs, 12 Dec) have no fallback numbers: the section is left out until the CSV exists."""
    path = os.path.join(D.folder, name)
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def sec_ppl_lengths(D, head):
    got = _csv_or_none(D, "ppl_llama2_lengths.csv")
    if not got or len(got[1]) < 2:
        return ""
    hdr, rows = got
    lens = [(r[0], num(r[1]), num(r[2])) for r in rows]
    chart_rows = [(f"{l} LoRA", [lo]) for l, lo, _ in lens if lo] + [(f"{l} Jenga", [je]) for l, _, je in lens if je]
    chart_rows.sort(key=lambda x: (int(x[0].split("K")[0]), x[0].endswith("Jenga")))
    xmax = max(v[0] for _, v in chart_rows) * 1.1 if chart_rows else 1
    chart = hbars(chart_rows, [("", BLUE)], xmax, list(range(0, int(xmax) + 1)),
                  "Perplexity on PG19 2M-token subset (lower is better)", lambda v: f"{v:.3f}", lambda v: str(v), rowh=26) if chart_rows else ""
    return ("<h3>1d. Perplexity at longer contexts, authors' adapters (job 06, to-do item 1)</h3>"
            + (f"<figure>{chart}</figure>" if chart else "")
            + table([esc(h) for h in hdr], [[esc(c) for c in r] for r in rows])
            + source_note("ppl_llama2_lengths.csv", False)
            + fa("همان آداپترهای نویسندگان (اگر آداپتر مخصوص آن طول نبود، آداپتر 8K) و همان ppl.py، روی همان ۲ میلیون توکن PG19."))


def sec_opt(D, head):
    ppl = _csv_or_none(D, "finetune_ppl.csv")
    train = _csv_or_none(D, "finetune_train.csv")
    if not ppl or not ppl[1]:
        return ""
    out = ("<h3>1e. OPT-1.3B: short fine-tune at 4K + perplexity (job 05, to-do item 2)</h3>"
           + table([esc(h) for h in ppl[0]], [[esc(c) for c in r] for r in ppl[1]]))
    if train and train[1]:
        out += table([esc(h) for h in train[0]], [[esc(c) for c in r] for r in train[1] if r[1] != "not run"])
    v = {r[0]: num(r[1]) for r in ppl[1]}
    if v.get("lora") and v.get("jenga"):
        head["Quality (OPT)"] = (f"OPT-1.3B after a short 4K fine-tune: LoRA PPL {v['lora']:.2f}, Jenga {v['jenga']:.2f} "
                                 f"({(v['jenga'] / v['lora'] - 1) * 100:+.1f}%).")
    return (out + source_note("finetune_ppl.csv", False)
            + fa("فاین‌تیون کوتاه با تنظیمات نویسندگان (lr 2e-5)؛ Jenga با پردیکتور تصادفی، مثل اسکریپت‌های OPT نویسندگان. ارزیابی همیشه با مدل dense."))


def sec_todo(path):
    if not path or not os.path.exists(path):
        return ""
    rows = []
    for line in open(path, encoding="utf-8"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and cells[0].isdigit():
            rows.append([esc(c.replace("`", "")) for c in cells[:5]])
    if not rows:
        return ""
    return ('<h2>4. Candidate additions (from Candidate_additions.md)</h2><div dir="rtl" class="fa">'
            + table(["#", "کار", "دسته", "زمان تخمینی GPU", "وضعیت"], rows) + "</div>")


def build(results, todo):
    D, head = Data(results), {}
    parts = [sec_memory(D, head), sec_time(D, head), sec_ppl_repro(D, head), sec_ppl_lengths(D, head), sec_opt(D, head)]
    novelty = [sec_rules_memory(D, head), sec_job11(D, head)]
    pred = sec_predictors(D, head)
    order = ["Memory", "Speed", "Quality", "Quality (OPT)", "Novelty: adaptive", "Novelty: predictor fix"]
    key = "".join(f"<tr><td>{k}</td><td>{head[k]}</td></tr>" for k in order if k in head)
    fbn = (f'<p class="src"><span class="flag">CSV not found, numbers from the written reports: {", ".join(D.fallback_used)}</span></p>'
           if D.fallback_used else "")
    body = (
        "<h1>Jenga on Blythe — combined results overview</h1>"
        "<div class=\"sub\">Reproduction (jobs 01–06) + novelty (jobs 07–11) · Llama-2-7B / OPT-1.3B · NVIDIA L40 48 GB (46 GB usable) · "
        "made by blythe/tools/make_overview.py</div>"
        + fa("این سند همه‌ی نتایج را یک‌جا نشان می‌دهد: بازتولید مقاله (حافظه، سرعت، PPL)، قانون‌های جدید انتخاب بلاک، و پردیکتورها قبل و بعد از رفع باگ. "
             "اعداد از فایل‌های CSV در blythe/results خوانده می‌شوند؛ هر جا فایلی نبوده، با برچسب زرد مشخص شده است.")
        + fbn
        + f'<div class="box"><b>Headline results</b><table class="key"><tbody>{key}</tbody></table></div>'
        + "<h2>1. Reproduction vs paper</h2>"
        + fa("A800 و A40 کارت‌های خود نویسندگان مقاله بوده‌اند؛ ما روی L40 اجرا کرده‌ایم.")
        + "".join(parts)
        + "<h2>2. Novelty: block-selection rules</h2>"
        + fa("fixed همان Jenga اصلی است؛ gradual و linear سهم بلاک‌ها را از لایه‌ی ۱۵ تا ۳۰ کم می‌کنند؛ "
             "adaptive آن‌قدر بلاک نگه می‌دارد تا ۹۰٪ امتیاز پیش‌بینی‌شده پوشش داده شود (بین ۲۰٪ و ۸۰٪).")
        + "".join(novelty) + pred + sec_todo(todo))
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Jenga results overview</title>'
            f"<style>{font_css()}{CSS}</style></head><body>{body}</body></html>")


def to_pdf(html_path):
    exe = next((shutil.which(n) for n in ["google-chrome", "chromium", "chromium-browser", "chrome"] if shutil.which(n)), None)
    if not exe:
        print("No Chrome/Chromium found: open the HTML in a browser and use Print -> Save as PDF.")
        return
    pdf = os.path.splitext(html_path)[0] + ".pdf"
    subprocess.run([exe, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", os.path.abspath(html_path)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    print(f"wrote {pdf}" if os.path.exists(pdf) else "PDF printing failed; use the HTML instead.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="blythe/results")
    ap.add_argument("--todo", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "overview.html")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(build(a.results, a.todo))
    print(f"wrote {out}")
    if a.pdf:
        to_pdf(out)
    sys.exit(0)
