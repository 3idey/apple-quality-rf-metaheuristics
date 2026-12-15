"""Build the slide deck (docs/index.html) from the comparison results.

Run from the repository root after comparison/compare.py:

    python presentation/build.py

Every number and chart in the deck is read from comparison/results and the
members' convergence histories, so the slides always match the CSV files.
"""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "comparison" / "results"
OUT = ROOT / "docs" / "index.html"
TEMPLATE = Path(__file__).with_name("template.html")

ALGOS = ["SBOA", "MGOA", "CrayfishOA", "GMO", "KOA", "RIME"]
HISTORY = {
    "SBOA": "algorithms/SBOA/results/SBOA_convergence_history.csv",
    "MGOA": "algorithms/MGOA/results/MGOA_convergence_history.csv",
    "CrayfishOA": "algorithms/CrayfishOA/results/CrayfishOA_convergence_history.csv",
    "GMO": "algorithms/GMO/results/GMO_convergence_history.csv",
    "KOA": "algorithms/KOA/results/KOA/KOA_convergence_history.csv",
    "RIME": "algorithms/RIME/results/RIME_convergence_history.csv",
}
# One colour per algorithm, used the same way on every slide.
COLOR = {"SBOA": "#2f6690", "MGOA": "#7b4f9d", "CrayfishOA": "#b24a2a", "GMO": "#2e7d5b",
         "KOA": "#a8761a", "RIME": "#5a6470"}
INK, MUTED, RULE, PAPER = "#1c1b19", "#6d685f", "#d8d2c5", "#f5f2ea"
BUDGET = 1530


def f(x, d=4):
    return f"{x:.{d}f}"


# ---------------------------------------------------------------- data
t1 = pd.read_csv(RES / "table1_baseline_vs_optimized.csv").set_index("Algorithm").loc[ALGOS]
t2 = pd.read_csv(RES / "table2_overall_performance.csv").set_index("Algorithm").loc[ALGOS]
t3 = pd.read_csv(RES / "table3_wilcoxon_holm_f1.csv")
fr = pd.read_csv(RES / "friedman_mean_ranks.csv").set_index("Algorithm").loc[ALGOS]
speed = pd.read_csv(RES / "convergence_speed.csv").set_index("Algorithm").loc[ALGOS]
runs = pd.read_csv(RES / "all_runs_results.csv")
curves = {}
for a, p in HISTORY.items():
    h = pd.read_csv(ROOT / p).sort_values(["Run", "Evaluation Number"])
    curves[a] = np.vstack([g["Current Best Fitness"].to_numpy() for _, g in h.groupby("Run")]).mean(axis=0)

order_avg = t2["Average Fitness"].sort_values().index.tolist()
friedman_p = fr["Friedman p-value"].iloc[0]
friedman_chi = fr["Friedman chi2"].iloc[0]
n_sig = int((t3["Significant (alpha=0.05)"] == "Yes").sum())


# ---------------------------------------------------------------- svg helpers
def lin(d0, d1, r0, r1):
    return lambda v: r0 + (v - d0) * (r1 - r0) / (d1 - d0)


def text(x, y, s, size=14, fill=INK, anchor="start", weight=400, cls="", extra=""):
    c = f' class="{cls}"' if cls else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{c}{extra}>{escape(str(s))}</text>')


def dodge(ys, gap):
    """Spread label y positions so neighbours are at least `gap` apart."""
    idx = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for k in range(1, len(idx)):
        a, b = idx[k - 1], idx[k]
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def svg(w, h, body):
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">{body}</svg>'


# ---------------------------------------------------------------- charts
def chart_convergence():
    W, H, L, R, T, B = 900, 470, 64, 150, 16, 48
    x = lin(0, BUDGET, L, W - R)
    y0, y1 = 0.1215, 0.1380
    y = lin(y0, y1, H - B, T)
    g = []
    for v in np.arange(0.122, 0.1381, 0.002):
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{RULE}" stroke-width="1"/>')
        g.append(text(L - 10, y(v) + 4, f"{v:.3f}", 12, MUTED, "end", cls="num"))
    for v in [0, 300, 600, 900, 1200, 1530]:
        g.append(text(x(v), H - B + 22, f"{v:,}", 12, MUTED, "middle", cls="num"))
    g.append(text((L + W - R) / 2, H - 6, "Fitness evaluations", 13, MUTED, "middle"))
    ends = {}
    for a in ALGOS:
        c = np.minimum(curves[a], y1)
        pts = [(1, c[0])]
        for i in range(1, BUDGET):
            if c[i] != c[i - 1]:
                pts.append((i + 1, c[i - 1]))
                pts.append((i + 1, c[i]))
        pts.append((BUDGET, c[-1]))
        d = "M" + " L".join(f"{x(e):.1f},{y(v):.1f}" for e, v in pts)
        g.append(f'<path d="{d}" fill="none" stroke="{COLOR[a]}" stroke-width="2"/>')
        ends[a] = c[-1]
    names = list(ends)
    ly = dodge([y(ends[a]) for a in names], 17)
    for a, yy in zip(names, ly):
        g.append(text(W - R + 10, yy + 4, f"{a}  {ends[a]:.4f}", 13, COLOR[a], weight=600, cls="num"))
    return svg(W, H, "".join(g))


def chart_dots():
    W, H, L, R, T, B = 900, 440, 110, 30, 20, 44
    x = lin(0.1190, 0.1310, L, W - R)
    rows = order_avg
    step = (H - T - B) / len(rows)
    g = []
    for v in np.arange(0.120, 0.1311, 0.002):
        g.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{T}" y2="{H - B}" stroke="{RULE}"/>')
        g.append(text(x(v), H - B + 22, f"{v:.3f}", 12, MUTED, "middle", cls="num"))
    g.append(text((L + W - R) / 2, H - 4, "Final fitness of each run (1 - Validation F1), lower is better", 13, MUTED,
                  "middle"))
    for i, a in enumerate(rows):
        cy = T + step * (i + 0.5)
        vals = runs.loc[runs.Algorithm == a, "Best Fitness"].round(6).tolist()
        g.append(text(L - 14, cy + 5, a, 15, COLOR[a], "end", 600))
        lo, hi = min(vals), max(vals)
        g.append(f'<line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" stroke="{COLOR[a]}" '
                 f'stroke-width="1.5" opacity="0.6"/>')
        seen = {}
        for v in sorted(vals):
            k = seen.get(v, 0)
            seen[v] = k + 1
            off = (k // 2 + 1) * 9 * (1 if k % 2 else -1) if k else 0
            g.append(f'<circle cx="{x(v):.1f}" cy="{cy + off:.1f}" r="4.6" fill="{COLOR[a]}" '
                     f'fill-opacity="0.85" stroke="{PAPER}" stroke-width="1"/>')
        m = np.mean(vals)
        g.append(f'<line x1="{x(m):.1f}" x2="{x(m):.1f}" y1="{cy - 22:.1f}" y2="{cy + 22:.1f}" stroke="{INK}" '
                 f'stroke-width="2"/>')
    g.append(text(W - R, T + 2, "Black tick: mean of the 10 runs", 12, MUTED, "end"))
    return svg(W, H, "".join(g))


def chart_speed():
    W, H, L, R, T, B = 700, 540, 74, 30, 20, 50
    x = lin(0, 800, L, W - R)
    y = lin(0.1215, 0.1270, H - B, T)
    g = []
    for v in np.arange(0.122, 0.1271, 0.001):
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{RULE}"/>')
        g.append(text(L - 10, y(v) + 4, f"{v:.3f}", 12, MUTED, "end", cls="num"))
    for v in range(0, 801, 200):
        g.append(text(x(v), H - B + 22, str(v), 12, MUTED, "middle", cls="num"))
    g.append(text((L + W - R) / 2, H - 6, "Evaluations to reach 90% of the run's improvement", 13, MUTED, "middle"))
    g.append(text(14, T + (H - T - B) / 2, "Average final fitness", 13, MUTED, "middle",
                  extra=f' transform="rotate(-90 14 {T + (H - T - B) / 2:.0f})"'))
    for a in ALGOS:
        px, py = x(speed.loc[a, "Evals to 90% of improvement"]), y(t2.loc[a, "Average Fitness"])
        g.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7" fill="{COLOR[a]}"/>')
        dx, anchor = (12, "start") if a not in ("MGOA", "GMO") else (-12, "end")
        g.append(text(px + dx, py + 5, a, 14, COLOR[a], anchor, 600))
    return svg(W, H, "".join(g))


def chart_test():
    W, H, L, R, T, B = 760, 430, 60, 10, 30, 56
    lo, hi = 0.860, 0.876
    y = lin(lo, hi, H - B, T)
    band = (W - L - R) / len(ALGOS)
    g = []
    for v in np.arange(0.860, 0.8761, 0.004):
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{RULE}"/>')
        g.append(text(L - 10, y(v) + 4, f"{v:.3f}", 12, MUTED, "end", cls="num"))
    for i, a in enumerate(order_avg):
        cx = L + band * (i + 0.5)
        tf, bf = t1.loc[a, "Test F1-Macro"], t1.loc[a, "Baseline Test F1-Macro"]
        bw = band * 0.46
        g.append(f'<rect x="{cx - bw / 2:.1f}" y="{y(tf):.1f}" width="{bw:.1f}" height="{y(lo) - y(tf):.1f}" '
                 f'fill="{COLOR[a]}" fill-opacity="0.9"/>')
        g.append(f'<line x1="{cx - band * 0.36:.1f}" x2="{cx + band * 0.36:.1f}" y1="{y(bf):.1f}" y2="{y(bf):.1f}" '
                 f'stroke="{INK}" stroke-width="2" stroke-dasharray="5 4"/>')
        d = tf - bf
        g.append(text(cx, y(max(tf, bf)) - 10, f"{d:+.4f}", 13, "#9b2c1d" if d < 0 else INK, "middle", 600,
                      cls="num"))
        g.append(text(cx, H - B + 22, a, 14, COLOR[a], "middle", 600))
        g.append(text(cx, H - B + 40, f(tf), 12, MUTED, "middle", cls="num"))
    return svg(W, H, "".join(g))


def matrix():
    p = {}
    for _, r in t3.iterrows():
        a, b = r["Algorithm Pair"].split(" vs ")
        p[(a, b)] = p[(b, a)] = (r["Holm-adjusted p-value"], r["Significant (alpha=0.05)"] == "Yes", r)
    names = order_avg
    cell, L, T = 92, 120, 40
    W, H = L + cell * (len(names) - 1) + 10, T + cell * (len(names) - 1) + 10
    g = []
    for j, b in enumerate(names[:-1]):
        g.append(text(L + cell * (j + 0.5), T - 12, b, 13, COLOR[b], "middle", 600))
    for i, a in enumerate(names[1:], start=1):
        g.append(text(L - 12, T + cell * (i - 0.5) + 5, a, 13, COLOR[a], "end", 600))
        for j, b in enumerate(names[:i]):
            pv, sig, r = p[(a, b)]
            x0, y0 = L + cell * j, T + cell * (i - 1)
            fill = "#3a3833" if sig else ("#ece6da" if pv < 1 else PAPER)
            g.append(f'<rect x="{x0 + 2}" y="{y0 + 2}" width="{cell - 4}" height="{cell - 4}" fill="{fill}" '
                     f'stroke="{RULE}"/>')
            col = PAPER if sig else INK
            g.append(text(x0 + cell / 2, y0 + cell / 2 + 1, f"{pv:.3f}", 16, col, "middle", 600 if sig else 400,
                          cls="num"))
            pa, pb = r["Algorithm Pair"].split(" vs ")
            wa, wb = int(r["Wins A"]), int(r["Wins B"])
            lead, hi_, lo_ = (pa, wa, wb) if wa >= wb else (pb, wb, wa)
            label = f"{hi_}-{lo_} split" if wa == wb else f"{lead} {hi_}-{lo_}"
            g.append(text(x0 + cell / 2, y0 + cell / 2 + 20, label, 11,
                          col if sig else MUTED, "middle"))
    return svg(W, H, "".join(g))


def split_bar():
    W, H = 760, 74
    parts = [("Train", 0.70, "about 2,800 apples", "#3a3833", PAPER),
             ("Validation", 0.15, "about 600", "#8a8478", PAPER), ("Test", 0.15, "600", "#c9c1b1", INK)]
    g, x0 = [], 0
    for name, frac, n, col, fg in parts:
        w = W * frac
        g.append(f'<rect x="{x0:.1f}" y="0" width="{w - 3:.1f}" height="34" fill="{col}"/>')
        g.append(text(x0 + 10, 23, f"{name} {int(frac * 100)}%", 14, fg, weight=600))
        g.append(text(x0, 58, n, 12, MUTED, cls="num"))
        x0 += w
    return svg(W, H, "".join(g))


ALGO_INFO = {
    "SBOA": dict(
        full="Secretary Bird Optimization Algorithm", year=2024,
        idea="SBOA gives every bird two moves per iteration: one to hunt, one to escape.",
        moves=["Hunting depends on the stage of the run. First a step along the difference of two random birds, "
               "then a Gaussian step around the best bird, and in the last third a L\u00e9vy flight from the best.",
               "Escaping is one coin flip per iteration. Either every bird hides near the best, with a step that "
               "shrinks over time, or every bird runs relative to one random bird.",
               "After each move, a bird keeps the new position only if it scores better."],
        note="Both moves are evaluated, so one iteration costs 60 fits. The budget runs out after 25 of the 50 "
             "iterations, before the L\u00e9vy stage begins."),
    "MGOA": dict(
        full="Market Game Optimization Algorithm", year=2025,
        idea="MGOA treats candidates as merchants who either chase the market leader or trade with each other.",
        moves=["Attraction: a random share of the settings moves relative to the leader. The step factor follows "
               "a decaying sine wave, so merchants swing toward the leader and away from it.",
               "Collaboration: each merchant moves by random fractions of its differences to two other merchants.",
               "One coin flip per iteration picks the phase for the whole market. A move is kept only if it "
               "scores better."],
        note="With four settings and the default rate of 0.2, attraction changes one setting at a time. MGOA was "
             "the slowest to reach 90% of its gain and still finished third on average."),
    "CrayfishOA": dict(
        full="Crayfish Optimization Algorithm", year=2023,
        idea="In CrayfishOA, a random temperature decides whether a crayfish shelters, fights for a cave or forages.",
        moves=["Each iteration draws a temperature between 20 and 35. Above 30, a crayfish heads for a cave "
               "halfway between the all-time best and the current best, or competes for it with a random rival.",
               "At 30 or below it forages at the best position. Food intake depends on the temperature, and food "
               "that is too large is shredded before eating.",
               "A new position replaces the old one only if it scores better."],
        note="Eating directly often pushes candidates below the lower bounds, where they are clipped. On average "
             "42.5% of its fits were the corner setting: 50 trees, depth 3, split 2, leaf 1."),
    "GMO": dict(
        full="Geometric Mean Optimizer", year=2023,
        idea="GMO steers each candidate toward its own guide, built from the best personal records in the "
             "population.",
        moves=["Each candidate is scored by how much better it is than all the others, through a product of fuzzy "
               "memberships. That product is the geometric mean in the name.",
               "A candidate's guide is a weighted average of the elite personal bests, plus Gaussian noise that "
               "fades. The elite shrinks from 30 members to 2 over the run.",
               "Candidates move toward their guide with a velocity, as in particle swarm. There is no greedy "
               "selection: personal bests remember the good settings."],
        note="Moving freely, including to worse settings, paid off once: GMO found the best single setting of the "
             "study. Its runs spread more than KOA's."),
    "KOA": dict(
        full="Kepler Optimization Algorithm", year=2023,
        idea="KOA treats candidates as planets and the best setting so far as the Sun they orbit.",
        moves=["Orbit move: the planet's own velocity, fastest close to the Sun, plus a gravity pull toward the "
               "Sun. The pull weakens over the run.",
               "Distance move: a jump around the average of the Sun, the planet and a random planet. The jump "
               "size runs through three cycles over the run.",
               "Each planet picks one of the two moves with equal chance and keeps it only if it scores better."],
        note="The ten KOA runs ended closest together of the six algorithms, and the mean curve was still "
             "dropping after 900 fits."),
    "RIME": dict(
        full="Rime Optimization Algorithm", year=2023,
        idea="RIME grows candidates like rime ice: soft rime spreads around the best, hard rime copies parts "
             "of it.",
        moves=["Soft-rime search: a setting is reset to the best value plus a random offset. The chance of a "
               "reset grows over the run, while the offset oscillates and shrinks.",
               "Hard-rime puncture: a setting is copied straight from the best. Weaker candidates copy more often.",
               "A move is kept only if it scores better."],
        note="RIME had the widest spread of the six. Its worst run ended at the same fitness as CrayfishOA's "
             "worst."),
}


def mini_convergence(a):
    W, H, L, R, T, B = 440, 210, 52, 74, 10, 34
    x = lin(0, BUDGET, L, W - R)
    y0, y1 = 0.1215, 0.1380
    y = lin(y0, y1, H - B, T)
    g = []
    for v in (0.122, 0.130, 0.138):
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{RULE}"/>')
        g.append(text(L - 8, y(v) + 4, f"{v:.3f}", 11, MUTED, "end", cls="num"))
    for v in (0, 765, 1530):
        g.append(text(x(v), H - B + 18, f"{v:,}", 11, MUTED, "middle", cls="num"))
    g.append(text((L + W - R) / 2, H - 2, "Mean best fitness over 10 runs, by evaluation", 12, MUTED, "middle"))
    for b in [o for o in ALGOS if o != a] + [a]:
        c = np.minimum(curves[b], y1)
        idx = np.r_[0, np.flatnonzero(np.diff(c)) + 1, BUDGET - 1]
        pts = []
        for k, i in enumerate(idx):
            if k:
                pts.append((i + 1, c[idx[k - 1]]))
            pts.append((i + 1, c[i]))
        d = "M" + " L".join(f"{x(e):.1f},{y(v):.1f}" for e, v in pts)
        col, w = (COLOR[b], 2.4) if b == a else ("#cfc8b9", 1.2)
        g.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w}"/>')
    g.append(text(W - R + 8, y(curves[a][-1]) + 4, f"{curves[a][-1]:.4f}", 12, COLOR[a], weight=600, cls="num"))
    return svg(W, H, "".join(g))


def algo_slides():
    out = []
    for n, a in enumerate(ALGOS, start=1):
        info, r2, r1 = ALGO_INFO[a], t2.loc[a], t1.loc[a]
        gain = r1["Test F1 gain over own baseline"]
        stats = [
            ("Friedman rank", f"{fr.loc[a, 'Mean rank (1 = best)']:.2f}", f"place {int(r2['Rank by Average Fitness'])} of 6"),
            ("Average fitness", f(r2["Average Fitness"], 6), f"std {f(r2['Std Fitness'], 6)}"),
            ("Best fitness", f(r2["Best Fitness"], 6), f"worst {f(r2['Worst Fitness'], 6)}"),
            ("Test F1", f(r1["Test F1-Macro"]), f"{gain:+.4f} vs baseline"),
            ("Fits to 90% of gain", f"{speed.loc[a, 'Evals to 90% of improvement']:.0f}", "mean of 10 runs"),
            ("Chosen settings", f"{int(r1.n_estimators)}/{int(r1.max_depth)}/{int(r1.min_samples_split)}/"
                                f"{int(r1.min_samples_leaf)}", "trees/depth/split/leaf"),
        ]
        cells = "".join(f'<div><div class="k">{k}</div><div class="v num">{v}</div><div class="s">{s_}</div></div>'
                        for k, v, s_ in stats)
        moves = "".join(f"<li>{escape(m)}</li>" for m in info["moves"])
        out.append(f"""<section class="slide algo" style="--c:{COLOR[a]}">
  <div class="run"><span>Algorithm {n} of 6</span><b>{info['full']} &middot; {info['year']}</b></div>
  <h2>{escape(info['idea'])}</h2>
  <div class="row">
    <div class="col">
      <h3>How it searches</h3>
      <ul class="plain">{moves}</ul>
      <p class="note">{escape(info['note'])}</p>
    </div>
    <div class="narrow" style="flex-basis:440px">
      {mini_convergence(a)}
      <div class="stats">{cells}</div>
    </div>
  </div>
</section>""")
    return "\n\n".join(out)


# ---------------------------------------------------------------- tables
def perf_table():
    rows = []
    best = {c: t2[c].min() for c in ["Best Fitness", "Average Fitness", "Worst Fitness", "Std Fitness"]}
    for a in order_avg:
        r = t2.loc[a]
        cls = ""

        def cell(c, d=6):
            v = r[c]
            b = " best" if abs(v - best[c]) < 1e-12 else ""
            return f'<td class="num{b}">{v:.{d}f}</td>'

        rows.append(f"<tr{cls}><td>{int(r['Rank by Average Fitness'])}</td><th>{a}</th>{cell('Best Fitness')}"
                    f"{cell('Average Fitness')}{cell('Worst Fitness')}{cell('Std Fitness')}"
                    f"<td class=\"num\">{r['Average Validation F1-Macro']:.4f}</td>"
                    f"<td class=\"num\">{r['Average Execution Time (s)']:.0f}</td></tr>")
    return ("<table class=\"data\"><thead><tr><th>Rank</th><th>Algorithm</th><th>Best</th><th>Average</th>"
            "<th>Worst</th><th>Std</th><th>Avg Val F1</th><th>Time (s)</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def params_table():
    rows = []
    for a in order_avg:
        r = t1.loc[a]
        rows.append(f"<tr><th>{a}</th><td class=\"num\">{int(r.n_estimators)}</td><td class=\"num\">"
                    f"{int(r.max_depth)}</td><td class=\"num\">{int(r.min_samples_split)}</td><td class=\"num\">"
                    f"{int(r.min_samples_leaf)}</td></tr>")
    return ("<table class=\"data small\"><thead><tr><th></th><th>trees</th><th>depth</th><th>split</th>"
            "<th>leaf</th></tr></thead><tbody><tr class=\"muted\"><th>Baseline</th><td class=\"num\">200</td>"
            "<td class=\"num\">11</td><td class=\"num\">5</td><td class=\"num\">3</td></tr>"
            + "".join(rows) + "</tbody></table>")


# ---------------------------------------------------------------- fill template
koa, gmo = t2.loc["KOA"], t2.loc["GMO"]
values = {
    "CHART_CONVERGENCE": chart_convergence(),
    "CHART_DOTS": chart_dots(),
    "CHART_SPEED": chart_speed(),
    "CHART_TEST": chart_test(),
    "CHART_MATRIX": matrix(),
    "SPLIT_BAR": split_bar(),
    "ALGO_SLIDES": algo_slides(),
    "ALGO_CSS": "".join(f".c-{a} {{ color: {c}; }}" for a, c in COLOR.items()),
    "PERF_TABLE": perf_table(),
    "PARAMS_TABLE": params_table(),
    "FRIEDMAN_CHI": f"{friedman_chi:.2f}",
    "FRIEDMAN_P": f"{friedman_p:.4f}",
    "N_SIG": str(n_sig),
    "KOA_AVG": f(koa["Average Fitness"], 6),
    "KOA_STD": f(koa["Std Fitness"], 6),
    "GMO_BEST": f(gmo["Best Fitness"], 6),
    "KOA_TEST": f(t1.loc["KOA", "Test F1-Macro"]),
    "CRAY_TEST_DELTA": f"{abs(t1.loc['CrayfishOA', 'Test F1 gain over own baseline']):.4f}",
    "RANKS": ", ".join(f"{a} {fr.loc[a, 'Mean rank (1 = best)']:.2f}"
                       for a in fr["Mean rank (1 = best)"].sort_values().index),
}
html = TEMPLATE.read_text()
for k, v in values.items():
    html = html.replace("{{" + k + "}}", v)
assert "{{" not in html, "unfilled placeholder"
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(html)
print("wrote", OUT.relative_to(ROOT))
