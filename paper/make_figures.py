"""Figures for the Junior paper, drawn from the real training logs.

  python make_figures.py --pretrain ../results/log_pretrain.txt --sft ../results/log_sft.txt --out figs/
"""
import argparse, os, re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEP = re.compile(r"^step (\d+)/(\d+) loss ([\d.]+) lr ([\de.+-]+) .*? ([\d.]+)k tok/s")
EVAL = re.compile(r"eval step (\d+): val_loss ([\d.]+)")
INK, GREY, RED = "#1b1a18", "#9a958e", "#c0392b"


def parse(path):
    tr, ev, seen = {}, {}, set()
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        m = STEP.match(line)
        if m:
            tr[int(m.group(1))] = (float(m.group(3)), float(m.group(4)), float(m.group(5)))
        m = EVAL.search(line)
        if m:
            ev[int(m.group(1))] = float(m.group(2))
    return dict(sorted(tr.items())), dict(sorted(ev.items()))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e3de", lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain", required=True)
    ap.add_argument("--sft", default=None)
    ap.add_argument("--resume_step", type=int, default=2286)
    ap.add_argument("--out", default="figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 9.5, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

    tr, ev = parse(a.pretrain)
    tokens = 491_520
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
    xs = [s * tokens / 1e9 for s in tr]
    ax[0].plot(xs, [v[0] for v in tr.values()], color=GREY, lw=0.9, label="training loss (per step)")
    ax[0].plot([s * tokens / 1e9 for s in ev], list(ev.values()), "o-", color=INK, ms=3.5, lw=1.4, label="validation loss (held-out news)")
    ax[0].set_xlabel("tokens seen (billions)"); ax[0].set_ylabel("cross-entropy loss (nats)")
    ax[0].set_ylim(2.8, 6.5)
    ax[0].axvline(a.resume_step * tokens / 1e9, color=RED, ls="--", lw=0.9)
    ax[0].text(a.resume_step * tokens / 1e9, 4.3, "session 2 \nresumes ", color=RED, ha="right", fontsize=8)
    ax[0].legend(frameon=False, fontsize=8, loc="upper right"); style(ax[0])
    ax[0].set_title("a) Pretraining", loc="left", fontsize=10)
    if a.sft and os.path.exists(a.sft):
        st, se = parse(a.sft)
        import numpy as np
        xs_, ys_ = np.array(list(st)), np.array([v[0] for v in st.values()])
        k = 25
        sm = np.convolve(ys_, np.ones(k) / k, mode="valid")
        ax[1].plot(xs_, ys_, color="#d9d5cf", lw=0.5)
        ax[1].plot(xs_[k - 1:], sm, color=GREY, lw=1.2, label="training loss (answers, smoothed)")
        ax[1].axvline(9779, color=RED, ls="--", lw=0.9)
        ax[1].text(9900, 2.42, "each GPU starts\nits second pass", color=RED, fontsize=8, va="bottom")
        if se:
            ax[1].plot(list(se), list(se.values()), "o-", color=INK, ms=3.5, lw=1.4, label="validation loss")
        ax[1].set_xlabel("fine-tuning step"); ax[1].set_ylim(1.5, 3.4); ax[1].legend(frameon=False, fontsize=8, loc="lower left")
    ax[1].set_title("b) Chat fine-tuning", loc="left", fontsize=10); style(ax[1])
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"loss.{ext}"), dpi=200, bbox_inches="tight")
    print("pretrain evals:", ev)

    # throughput per session
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.plot(list(tr), [v[2] for v in tr.values()], color=INK, lw=0.8)
    ax.axvline(a.resume_step, color=RED, ls="--", lw=0.9)
    ax.set_xlabel("step"); ax.set_ylabel("tokens / s (2 × T4)"); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "throughput.pdf"))


if __name__ == "__main__":
    main()
