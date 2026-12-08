"""
Figures for the report (current model: Go and NoGo populations that excite and inhibit one
output neuron, opposite-sign credit), sized for IEEE two-column pages (full width 7.16 in).
Writes figures/report/fig*_*.{pdf,png}; each panel is also written alone (fig1_model_a.pdf, ...)
for LaTeX subfigures. Include those at natural size (no width=) so the text stays 7-8.5 pt.

  fig1  model: the network, and a simulated silent B trial then a rewarded A trial
        (pathway eligibility; reference implementation, tau_e 1 s)
  fig2  reward delay x uniform tau_e (logs/delay_sweep_pop_single_opponent_iti4-8). Column width.
  fig3  inter-trial interval x tau_e (logs/pop_sweep_single_opponent[_iti*]) and B->NoGo over trials
  fig4  extinction with a response cost (logs/pop_extinction_single_opponent_iti2-4_cost):
        P(Go | A) under the critic at costs 0 and 0.3 over training and extinction (100%
        reinforcement), and runs extinguished vs every cost at 100% and 50%. Column width.

    python report_figs.py            # all whose logs exist
    python report_figs.py 1 3        # some
"""
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
from matplotlib.transforms import Bbox

import style   # shared colours; its rcParams are overridden below

INK, INK_2, MUTED, GRID = style.INK, style.INK_2, style.MUTED, style.GRID
COL_A, COL_B, GO, NOGO = "#eb6834", "#1baf7a", "#2a78d6", "#c2307a"
REF, VAR = "#2a78d6", "#eb6834"
RAMP = style.RAMP
FULL = 7.16
COLUMN = 3.5
OUT = Path("figures/report")
ITI_LOGS = [("0.1–1 s", "pop_sweep_single_opponent"), ("1–2 s", "pop_sweep_single_opponent_iti1-2"),
            ("2–4 s", "pop_sweep_single_opponent_iti2-4"), ("4–8 s", "pop_sweep_single_opponent_iti4-8")]
ITI_COLS = [RAMP[i] for i in np.linspace(1, len(RAMP) - 1, len(ITI_LOGS)).round().astype(int)]
DELAY_LOG = "delay_sweep_pop_single_opponent_iti4-8"
EXT_LOG = "pop_extinction_single_opponent_iti2-4_cost"
EXT_COSTS = [0.0, 0.3]          # costs drawn as curves in fig4 a (panel b shows every cost)

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.titlepad": 5, "lines.linewidth": 1.3,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})


def load(name):
    return json.loads(Path(f"logs/{name}.json").read_text())


def save(fig, name, panels=(), hide=(), prep=None):
    """Write the whole figure, then each panel alone as {name}_{a,b,...} for LaTeX subfigures.
    Panel titles are only the letter (captions explain the panels); panel files drop it, since
    subcaption adds it, and hide `hide` (figure-level keys). `prep` runs first, to make
    shared-axis panels stand alone. A panel is an axes, or a tuple of axes saved together
    (lettered by the first)."""
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    for art in hide:
        art.set_visible(False)
    if prep:
        prep()
    groups = [p if isinstance(p, tuple) else (p,) for p in panels]
    for g in groups:
        t = g[0].get_title(loc="left")
        g[0].set_title("" if len(t) == 1 else t, loc="left")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for letter, g in zip("abcdefgh", groups):
        boxes = [ax.get_tightbbox(renderer) for ax in g]
        bb = Bbox([[min(b.x0 for b in boxes), min(b.y0 for b in boxes)],
                   [max(b.x1 for b in boxes), max(b.y1 for b in boxes)]])
        bb = bb.transformed(fig.dpi_scale_trans.inverted()).padded(0.03)
        for other in fig.axes:          # keep neighbouring panels out of the crop
            other.set_visible(other in g)
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{name}_{letter}.{ext}", dpi=300, bbox_inches=bb)
        for other in fig.axes:
            other.set_visible(True)
    plt.close(fig)
    print(f"wrote {OUT / name}.{{pdf,png}}" + (f" and panels {'abcdefgh'[:len(groups)]}" if groups else ""))


def tau_label(t):
    return f"{t:g}" if t < 1000 else f"{t / 1000:g} s"


# ---------------------------------------------------------------- figure 1
def example_trace(tau_e=1000.0, iti_ms=500, delay_ms=600, after_ms=600):
    """A silent B trial, an ITI, then an A trial that ends in Go and is rewarded +1 after the delay.
    Same step as pop_task.run_trial (single readout, opposite-sign credit). Tries seeds until the
    untrained network stays silent on B and responds to A."""
    import pop_task as task
    for seed in range(200):
        fc, lif, learner = task.make_net(tau_e=tau_e, seed=seed)
        state = dict(mem=torch.zeros(1, 2 * task.N_POP), spk=torch.zeros(1, 2 * task.N_POP),
                     mem_out=torch.zeros(1))
        rec = dict(elig=[], pre=[], pop=[], out=[])

        def step(src):
            pre = torch.zeros(1, 2 * task.N_IN)
            if src is not None:
                pre[0, src * task.N_IN:(src + 1) * task.N_IN] = (torch.rand(task.N_IN) < task.RATE_IN).float()
            with torch.no_grad():
                cur = fc(pre) + task.NOISE * torch.randn_like(state["mem"]) \
                    - task.W_INH * state["spk"] @ task.CROSS
                state["spk"], state["mem"] = lif(cur, state["mem"])
                spk = state["spk"]
                net_go = spk[0, task.POP == task.GO].sum() - spk[0, task.POP == task.NOGO].sum()
                out, state["mem_out"] = lif(task.W_OUT * net_go + task.NOISE * torch.randn(1), state["mem_out"])
            learner.step(pre, state["spk"])
            rec["elig"].append(learner.elig.view(2, task.N_POP, 2, task.N_IN).mean((1, 3)).clone())
            rec["pre"].append(pre[0].clone())
            rec["pop"].append(state["spk"][0].clone())
            rec["out"].append(float(out[0]))
            return float(out[0]) > 0

        marks = []
        t0 = len(rec["out"])
        if any(step(task.B) for _ in range(task.T_MAX)):
            continue                                   # want a silent (correct) B trial
        marks.append(("B", t0, len(rec["out"])))
        for _ in range(iti_ms):
            step(None)
        t0 = len(rec["out"])
        if not any(step(task.A) for _ in range(task.T_MAX)):
            continue                                   # want a Go on A
        marks.append(("A", t0, len(rec["out"])))
        for _ in range(delay_ms):
            step(None)
        marks.append(("reward", len(rec["out"]), len(rec["out"])))
        e_at_reward = rec["elig"][-1].clone()
        learner.reward(1.0 * task.SIGN)
        for _ in range(after_ms):
            step(None)
        out = {k: torch.stack(v).numpy() for k, v in rec.items() if k != "out"}
        out["out"] = np.array(rec["out"])
        return out, marks, e_at_reward.numpy(), seed
    raise RuntimeError("no seed gave a silent B trial and a Go on A")


def fig1():
    import pop_task as task
    fig = plt.figure(figsize=(FULL, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 2.6], wspace=0.22)
    a = fig.add_subplot(gs[0])
    sub = gs[1].subgridspec(2, 1, height_ratios=[1, 2.1], hspace=0.08)
    r, c = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.axis("off")

    def node(x, y, col, rad, fill=True):
        pos = a.get_position()   # keep circles round in an axes that is not square
        ratio = (pos.width * fig.get_figwidth()) / (pos.height * fig.get_figheight())
        a.add_patch(Ellipse((x, y), 2 * rad, 2 * rad * ratio, facecolor=col if fill else "white",
                            edgecolor=col, lw=1.1, zorder=3))

    def arrow(p, q, col=INK_2, style="-|>", lw=0.8):
        a.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, color=col, lw=lw,
                                    shrinkA=3, shrinkB=4, zorder=2))

    a.set_title("a", loc="left")
    ya, yb = 0.7, 0.36                                 # rows: A / Go, B / NoGo
    for y, col, lbl in ((ya, COL_A, "A"), (yb, COL_B, "B")):
        for k in range(4):
            node(0.1, y + (k - 1.5) * 0.06, col, 0.02)
        a.text(0.01, y, lbl, ha="center", va="center", color=col, fontsize=8, fontweight="bold")
    for y, col in ((ya, GO), (yb, NOGO)):
        for k in range(4):
            node(0.48, y + (k - 1.5) * 0.06, col, 0.02)
    a.text(0.48, 0.85, "Go", ha="center", fontsize=7, color=GO, fontweight="bold")
    a.text(0.48, 0.22, "NoGo", ha="center", va="top", fontsize=7, color=NOGO, fontweight="bold")
    for ys in (ya, yb):
        for yt in (ya, yb):
            arrow((0.13, ys), (0.44, yt), COL_A if ys > 0.5 else COL_B, lw=0.8)
    arrow((0.55, ya - 0.1), (0.55, yb + 0.1), INK, "<|-|>", 0.9)          # mutual inhibition
    a.text(0.575, (ya + yb) / 2, "−0.5", ha="left", va="center", fontsize=6.3, color=INK)
    node(0.86, 0.53, INK, 0.06, fill=False)
    a.text(0.86, 0.53, "out", ha="center", va="center", fontsize=6.3)
    arrow((0.52, ya), (0.82, 0.57), GO, "-|>", 1.1)
    arrow((0.52, yb), (0.82, 0.49), NOGO, "-|>", 1.1)
    a.text(0.66, 0.665, "+0.4", color=GO, fontsize=6.3, ha="center", va="bottom")
    a.text(0.62, 0.375, "−0.4", color=NOGO, fontsize=6.3, ha="center", va="top")

    rec, marks, e_rew, _ = example_trace()
    tt = np.arange(len(rec["out"])) / 1000
    r.set_title("b", loc="left")
    for ax in (r, c):
        for kind, t0, t1 in marks:
            if kind in ("A", "B"):
                ax.axvspan(t0 / 1000, t1 / 1000, color=COL_A if kind == "A" else COL_B, alpha=0.13, lw=0)
            else:
                ax.axvline(t0 / 1000, color=INK, lw=0.9)
        ax.set_xlim(0, tt[-1])
    rows = [("A", rec["pre"][:, :task.N_IN].sum(1), COL_A), ("B", rec["pre"][:, task.N_IN:].sum(1), COL_B),
            ("Go", rec["pop"][:, (task.POP == task.GO).numpy()].sum(1), GO),
            ("NoGo", rec["pop"][:, (task.POP == task.NOGO).numpy()].sum(1), NOGO), ("out", rec["out"], INK)]
    for k, (lbl, v, col) in enumerate(rows):
        y = len(rows) - 1 - k
        r.vlines(tt[v > 0], y - 0.35, y + 0.35, color=col, lw=0.5 if lbl != "out" else 1.2)
    r.set_yticks(range(len(rows)), [x[0] for x in rows][::-1], fontsize=6.3)
    r.set_ylim(-0.6, len(rows) - 0.4)
    r.tick_params(axis="x", labelbottom=False, length=0)
    r.grid(False)
    for s in ("top", "right"):
        r.spines[s].set_visible(False)
    e = rec["elig"]
    for (p, g), col, ls, lbl in (((0, 0), GO, "-", "A→Go"), ((1, 0), NOGO, "-", "A→NoGo"),
                                 ((0, 1), GO, (0, (3, 2)), "B→Go"), ((1, 1), NOGO, (0, (3, 2)), "B→NoGo")):
        c.plot(tt, e[:, p, g], color=col, ls=ls, lw=1.1, label=lbl)
    rew = [m for m in marks if m[0] == "reward"][0][1] / 1000
    c.axhline(0, color=MUTED, lw=0.6)
    c.text(rew + 0.03, 0.97, "reward", transform=c.get_xaxis_transform(), va="top", fontsize=6.3)
    c.set_xlabel("time (s)")
    c.set_ylabel("mean eligibility")
    c.legend(loc="upper right", bbox_to_anchor=(0.82, 1.0), frameon=False, handlelength=1.8)
    c.grid(axis="x", visible=False)
    save(fig, "fig1_model", (a, (r, c)))
    print("  eligibility at the reward [Go, NoGo] x [A, B]:", np.round(e_rew, 4).tolist())


# ---------------------------------------------------------------- figure 2
def delay_cells(name):
    d = load(name)
    cells = {}
    for r in d["results"]:
        key = tuple(r["tau_e"]) if isinstance(r["tau_e"], list) else r["tau_e"]
        cells.setdefault((r["delay_mean"], key), []).append(r["trials_to_criterion"])
    delays = sorted({k[0] for k in cells})
    taus = list(dict.fromkeys(k[1] for k in cells))
    return d, cells, delays, taus


def stats(v):
    s = sorted(x if x is not None else math.inf for x in v)
    return s[len(s) // 2], sum(x < math.inf for x in s), len(s)


def heat(ax, cells, delays, taus, title):
    """Median trials to criterion per cell (runs that never learned count as infinite); grey: fewer
    than half the runs learned."""
    cmap = LinearSegmentedColormap.from_list("speed", RAMP[::-1])
    norm = LogNorm(5, 300)
    nu = sum(not isinstance(t, tuple) for t in taus)
    xs = [j + (0.35 if j >= nu else 0) for j in range(len(taus))]
    for i, dl in enumerate(delays):
        for j, t in enumerate(taus):
            med = stats(cells[(dl, t)])[0]
            learned = med < math.inf
            ax.add_patch(Rectangle((xs[j] - 0.5, i - 0.5), 1, 1, facecolor=cmap(norm(med)) if learned else "#eceae4",
                                   edgecolor="white", lw=1.2))
            if learned:
                ax.text(xs[j], i, f"{med:g}", ha="center", va="center", fontsize=6,
                        color="white" if norm(med) < 0.6 else INK)
    labels = [tau_label(t) if not isinstance(t, tuple) else f"LU\n{t[0] / 1000:g}\n–{t[1] / 1000:g} s"
              for t in taus]
    ax.set_xticks(xs, labels, fontsize=6.3)
    ax.set_yticks(range(len(delays)), [f"{dl / 1000:g} s" for dl in delays])
    ax.set_xlim(-0.5, xs[-1] + 0.5)
    ax.set_ylim(-0.5, len(delays) - 0.5)
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color="#eceae4", label="fewer than half learned")],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, borderaxespad=0.0, handlelength=1.0,
              borderpad=0.0)


def fig2():
    d, cells, delays, taus = delay_cells(DELAY_LOG)
    taus = [t for t in taus if not isinstance(t, tuple)]     # uniform tau_e only (log-uniform: text)
    fig, a = plt.subplots(figsize=(COLUMN, 2.3))
    heat(a, cells, delays, taus, "")         # single panel: the caption names it
    a.set_ylabel("mean reward delay")
    a.set_xlabel("τₑ (ms unless marked)")
    save(fig, "fig2_delay_tau")


# ---------------------------------------------------------------- figure 3
def fig3():
    taus = [20, 50, 100, 200, 500, 1000, 2000, 5000]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 2.15), gridspec_kw=dict(wspace=0.42))
    for (lbl, name), col in zip(ITI_LOGS, ITI_COLS):
        d = load(name)
        rows = [r for r in d["results"] if r["delay"] != [0, 0]]
        n = [sum(r["trials_to_criterion"] is not None for r in rows if r["tau_e"] == t) for t in taus]
        fa = [1 - np.mean([r["curve"][-1][2] for r in rows if r["tau_e"] == t]) for t in taus]
        a.plot(taus, n, color=col, marker="o", ms=2.8, label=lbl)
        b.plot(taus, fa, color=col, marker="o", ms=2.8, label=lbl)
        sel = [r for r in rows if r["tau_e"] == 1000]
        w = np.mean([[x[1][1] for x in r["w_block_curve"]] for r in sel], 0)   # NoGo <- B
        c.plot(np.arange(len(w)) * d["eval_every"], w, color=col, label=lbl)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks(taus, [tau_label(t) if t in (20, 100, 500, 2000) else "" for t in taus], fontsize=6.3)
        ax.minorticks_off()
        ax.set_xlabel("τₑ (ms unless marked)")
    a.set_ylim(-0.5, 21)
    a.set_yticks([0, 5, 10, 15, 20])
    a.set_ylabel("runs learned by trial 300 (of 20)")
    a.set_title("a", loc="left")
    a.legend(title="ITI", title_fontsize=6.5, loc="upper left", frameon=False, handlelength=1.4)
    b.set_ylim(0, 0.82)
    b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    b.set_ylabel("false alarms on B, trial 300")
    b.set_title("b", loc="left")
    b.legend(title="ITI", title_fontsize=6.5, loc="upper center", frameon=False, handlelength=1.4)
    c.set_xlim(0, 300)
    c.set_ylim(0, 0.3)
    c.set_xlabel("trial")
    c.set_ylabel("mean B→NoGo weight")
    c.set_title("c", loc="left")
    c.legend(loc="lower left", frameon=False, handlelength=1.4, ncol=2, columnspacing=0.8)
    save(fig, "fig3_iti", (a, b, c))


# ---------------------------------------------------------------- figure 4
def fig4():
    d = load(EXT_LOG)
    costs, n_train, n_ext, alpha = d["go_costs"], d["n_train"], d["n_ext"], d["critic_lr"]
    cols = [RAMP[1], RAMP[-1]]
    pick = lambda g, c, p: [r for r in d["results"] if r["go_cost"] == g and r["critic"] == c and r["p_reward"] == p]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLUMN, 2.15), gridspec_kw=dict(wspace=0.5))
    a.axvspan(n_train, n_train + n_ext, color=MUTED, alpha=0.12, lw=0)
    a.axhline(d["ext_level"], color=INK_2, lw=0.7, ls=(0, (3, 2)))
    for g, col in zip(EXT_COSTS, cols):
        cu = np.array([r["curve"] for r in pick(g, alpha, 1.0)])
        a.plot(cu[0, :, 0], cu[:, :, 1].mean(0), color=col, label=f"{g:g}")
    a.set_xlim(0, n_train + n_ext)
    a.set_xticks([0, 300, 600, 900])
    a.set_xlabel("trial")
    a.set_ylim(0, 1.04)
    a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a.set_ylabel("P(Go | A)")
    a.set_title("a", loc="left")
    a.legend(title="cost c", title_fontsize=6.5, loc="lower left", frameon=False, handlelength=1.4)
    for crit, col, lbl in ((None, REF, "raw"), (alpha, VAR, "critic")):
        for p, ls in ((1.0, "-"), (0.5, (0, (3, 2)))):
            n = [sum(r["trials_to_extinction"] is not None for r in pick(g, crit, p)) for g in costs]
            b.plot(costs, n, color=col, ls=ls, marker="o", ms=2.8, label=f"{lbl}, {p:.0%}")
    b.set_xticks(costs, [f"{g:g}" for g in costs])
    b.set_ylim(-0.5, 39)
    b.set_yticks([0, 5, 10, 15, 20])
    b.set_xlabel("cost c per Go")
    b.set_ylabel("runs extinguished (of 20)")
    b.set_title("b", loc="left")
    b.legend(title="reinforced", title_fontsize=6.5, loc="upper left", frameon=False, handlelength=2.0,
             fontsize=6.0, borderaxespad=0.2)
    save(fig, "fig4_extinction", (a, b))


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4"]
    for k in which:
        if k == "2" and not Path(f"logs/{DELAY_LOG}.json").exists():
            print(f"skip fig2: logs/{DELAY_LOG}.json not written yet")
            continue
        {"1": fig1, "2": fig2, "3": fig3, "4": fig4}[k]()
