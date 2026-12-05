"""Aggregate out/eval/*.json into the cross-embodiment results table (markdown + json) and chart (png).

usage: python scripts/summarize_results.py --out out/results
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TASKS = ["stack_cubes", "bar_lift", "peg_insertion"]
ROBOTS = ["dk1", "so101"]
NAME = {"dk1": "DK-1", "so101": "SO-101", "stack_cubes": "Stack cubes", "bar_lift": "Bar lift",
        "peg_insertion": "Peg insertion"}
IN_COLOR, ZS_COLOR = "#2a78d6", "#eb6834"  # categorical slots 1, 2 of the reference palette
SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="out/eval")
    ap.add_argument("--out", default="out/results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res, timing, stages = {}, [], {}
    for tr in ROBOTS:
        for task in TASKS:
            p = Path(args.eval) / f"act_{tr}_{task}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())
            n = {r: sum(e["rig"] == r for e in d["episodes"]) for r in d["success_rate"]}
            for rig, sr in d["success_rate"].items():
                ex = rig.split("_")[0]
                res[(tr, task, ex)] = (sr, n[rig])
                stages[(tr, task, ex)] = d.get("stage_rates", {}).get(rig, {})
            timing.append(d["timing_ms_median"])
    rows = ["| task | trained on | in-embodiment | zero-shot on other robot |", "|---|---|---|---|"]
    for task in TASKS:
        for tr in ROBOTS:
            ex = [r for r in ROBOTS if r != tr][0]
            if (tr, task, tr) in res:
                a, na = res[(tr, task, tr)]
                b, nb = res.get((tr, task, ex), (float("nan"), 0))
                rows.append(f"| {NAME[task]} | {NAME[tr]} | {a:.0%} ({round(a * na)}/{na}) on {NAME[tr]} | "
                            f"{b:.0%} ({round(b * nb)}/{nb}) on {NAME[ex]} |")
    mean_in = np.mean([v[0] for k, v in res.items() if k[0] == k[2]]) if res else float("nan")
    mean_zs = np.mean([v[0] for k, v in res.items() if k[0] != k[2]]) if res else float("nan")
    rows.append(f"| **mean** | | **{mean_in:.0%}** | **{mean_zs:.0%}** |")
    tim = {k: float(np.median([t[k] for t in timing])) for k in timing[0]} if timing else {}
    md = "\n".join(rows)
    # ablation: head camera only (no wrist cameras), bar lift
    abl = {}
    for tr in ROBOTS:
        p = Path(args.eval) / "ablation" / f"act_{tr}_bar_lift_headonly.json"
        if p.exists():
            abl[tr] = json.loads(p.read_text())["success_rate"]
    if abl:
        md += ("\n\n**Ablation, bar lift: all 3 cameras vs head camera only** (success, in-embodiment / zero-shot):\n\n"
               "| trained on | cameras | in-embodiment | zero-shot |\n|---|---|---|---|\n")
        for tr in ROBOTS:
            ex = [r for r in ROBOTS if r != tr][0]
            if (tr, "bar_lift", tr) in res:
                md += (f"| {NAME[tr]} | head + 2 wrists | {res[(tr, 'bar_lift', tr)][0]:.0%} | "
                       f"{res[(tr, 'bar_lift', ex)][0]:.0%} |\n")
            if tr in abl:
                md += (f"| {NAME[tr]} | head only | {abl[tr][tr + '_common']:.0%} | {abl[tr][ex + '_common']:.0%} |\n")
    # stage-wise progress: share of the 10 test scenes in which each stage was reached
    md += "\n\n**Stage-wise progress** (share of test scenes in which a stage was reached; in → zero-shot):\n\n"
    md += "| task | trained on | stage | in-embodiment | zero-shot |\n|---|---|---|---|---|\n"
    for task in TASKS:
        for tr in ROBOTS:
            ex = [r for r in ROBOTS if r != tr][0]
            for k, v in stages.get((tr, task, tr), {}).items():
                z = stages.get((tr, task, ex), {}).get(k, float("nan"))
                md += f"| {NAME[task]} | {NAME[tr]} | {k} | {v:.0%} | {z:.0%} |\n"
    if tim:
        md += (f"\n\nMedian per-step latency in the eval loop (embomask + ACT, 3 cameras): "
               f"{tim.get('embomask', 0) + tim.get('policy', 0):.0f} ms "
               f"(embomask {tim.get('embomask', 0):.0f} ms, ACT {tim.get('policy', 0):.1f} ms).")
    (out / "results.md").write_text(md + "\n")
    json.dump(dict(results={f"{a}|{b}|{c}": v for (a, b, c), v in res.items()},
                   stages={f"{a}|{b}|{c}": v for (a, b, c), v in stages.items()}, mean_in_embodiment=mean_in,
                   mean_zero_shot=mean_zs, timing_ms=tim), open(out / "results.json", "w"), indent=1)

    # chart: small multiples, one panel per training embodiment
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, facecolor=SURFACE)
    x, w = np.arange(len(TASKS)), 0.36
    for ax, tr in zip(axes, ROBOTS):
        ex = [r for r in ROBOTS if r != tr][0]
        a = [res.get((tr, t, tr), (np.nan, 0))[0] * 100 for t in TASKS]
        b = [res.get((tr, t, ex), (np.nan, 0))[0] * 100 for t in TASKS]
        ax.set_facecolor(SURFACE)
        for xs, vals, col, lab in [(x - w / 2 - 0.01, a, IN_COLOR, "in-embodiment"),
                                   (x + w / 2 + 0.01, b, ZS_COLOR, "zero-shot on the other robot")]:
            bars = ax.bar(xs, vals, w, color=col, label=lab, zorder=2)
            for bx, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(bx.get_x() + bx.get_width() / 2, v + 2, f"{v:.0f}", ha="center", va="bottom",
                            fontsize=8, color=INK2)
        ax.set_xticks(x, [NAME[t] for t in TASKS], fontsize=9, color=INK)
        ax.set_title(f"Trained on {NAME[tr]}  (zero-shot = executed on {NAME[ex]})", fontsize=9.5, color=INK, loc="left")
        ax.set_ylim(0, 110)
        ax.grid(axis="y", color="#e6e5e1", lw=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#b9b8b2")
        ax.tick_params(axis="y", colors=INK2, labelsize=8, length=0)
    axes[0].set_ylabel("success rate (%)", fontsize=9, color=INK2)
    fig.suptitle("Embodiment-free ACT: in-embodiment vs zero-shot cross-embodiment (sim, 10 test scenes)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=2,
               labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out / "results.png", dpi=160, facecolor=SURFACE)
    print(md)


if __name__ == "__main__":
    main()
