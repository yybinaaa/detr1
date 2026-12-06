"""Rebuild both ICME figures from the archived, paired test-set runs."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results"
DOSE = RESULTS / "contrast_dose_issue189_2026-12-03/d1_complete/seed_metrics.csv"
SEGMENTS = RESULTS / "neu_det_precision_segments_issue180_boundary_fp16_20261130/variants.csv"
STAGES = RESULTS / "neu_det_backbone_stages_issue182_2026-12-01/verified_run/report_data.json"
COLORS = ("#146477", "#a5531e")
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.spines.top": False,
    "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.linewidth": .7, "legend.frameon": False, "savefig.facecolor": "white",
})


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(filename, rows):
    with (HERE / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.svg")
    fig.savefig(HERE / f"{name}.png", dpi=300)
    plt.close(fig)


def dose_figure():
    groups = defaultdict(dict)
    points = []
    for r in records(DOSE):
        if not r["模型"].endswith("-R18A"):
            continue
        dataset = {"lohi": "LoHi-WELD", "neu": "NEU-DET"}[r["档位"].split("_")[0]]
        x, seed = float(r["test 像素标准差"]), int(r["Seed"])
        loss = float(r["L（pp）"])
        fp16, int8 = float(r["TRT FP16 test AP"]), float(r["TRT INT8 test AP"])
        assert abs(loss - (fp16 - int8)) <= .00011
        cell = groups[dataset, x]
        assert seed not in cell
        cell[seed] = loss
        points.append(dict(dataset=dataset, condition=r["档位"], model=r["模型"], seed=seed,
                           pixel_sd=x, fp16_ap_pct=fp16, int8_ap_pct=int8, loss_pp=loss))
    assert len(points) == 45 and len(groups) == 9
    assert all(set(v) == set(range(42, 47)) for v in groups.values())
    write_rows("dose-source.csv", points)
    fig, ax = plt.subplots(figsize=(3.45, 2.5), layout="constrained")
    ax.axhline(0, color="0.6", lw=.7)
    for dataset, color, marker in zip(("NEU-DET", "LoHi-WELD"), COLORS, ("o", "s")):
        levels = sorted(x for d, x in groups if d == dataset)
        values = [list(groups[dataset, x].values()) for x in levels]
        ax.errorbar(levels, [mean(v) for v in values], yerr=[stdev(v) for v in values],
                    fmt=marker+"-", label=dataset, color=color, lw=1.5,
                    ms=4, capsize=3, elinewidth=1)
    ax.set(xlabel="Image contrast (mean within-image SD)",
           ylabel="FP16 − INT8 test AP (pp)", ylim=(-.22, 5.25))
    ax.grid(axis="y", color=".91", linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    save(fig, "contrast-dose")


def localization_figure():
    points = []
    for r in records(SEGMENTS):
        if r["group"] == "A":
            assert r["outcome"] == "evaluated" and json.loads(r["fp16_segments_with_int8"]) == []
            points.append(dict(issue=180, target=r["tested_segment"], seed=int(r["seed"]),
                               recovery_pct=100 * float(r["recovery_ratio"]), verified=True))
    for r in json.loads(STAGES.read_text(encoding="utf-8"))["rows"]:
        if len(r["stages"]) == 1:
            assert r["outcome"] == "evaluated"
            points.append(dict(issue=182, target=r["stages"][0], seed=r["seed"],
                               recovery_pct=100 * r["recovery_ratio"],
                               verified=r["requested_stages_int8_zero"]))
    assert len(points) == 24
    write_rows("localization-source.csv", points)
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(7.0, 2.75), layout="constrained")
    panels = [("a   Network segments", ["backbone", "encoder", "decoder", "heads"]),
              ("b   Backbone stages", ["stem", "res2", "res3", "res4", "res5"])]
    for ax, (title, targets) in zip(axes, panels):
        for y, target in enumerate(targets):
            rows = sorted((p for p in points if p["target"] == target), key=lambda p: p["seed"])
            if target == "encoder":
                assert not rows
                ax.text(3, y, "No isolated FP16 run", va="center", color=".38", fontsize=7)
                continue
            assert [p["seed"] for p in rows] == [42, 43, 44]
            if not all(p["verified"] for p in rows):
                assert target in ("res4", "res5")
                ax.text(3, y, "Precision check failed", va="center", color=".38", fontsize=7)
                continue
            values = [p["recovery_pct"] for p in rows]
            color = COLORS[0] if target in ("stem", "backbone") else "#555b65"
            ax.hlines(y, min(values), max(values), color=color, lw=1)
            ax.scatter(values, [y-.12, y, y+.12], s=17, facecolor="white",
                       edgecolor=color, lw=.8, zorder=3)
            ax.scatter(mean(values), y, marker="D", s=23, color=color, zorder=4)
        ax.set_yticks(range(len(targets)), [s.capitalize() for s in targets])
        ax.set_ylim(len(targets)-.5, -.5)
        ax.set_xlim(-41, 136)
        ax.set_xticks([-25, 0, 25, 50, 75, 100, 125])
        ax.axvline(0, color=".52", lw=.7)
        ax.axvline(100, color=".68", ls="--", lw=.8)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.supxlabel("Share of the FP16–INT8 test AP gap recovered (%)", fontsize=8)
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=".3", label="Seed"),
               Line2D([], [], marker="D", ls="", color=".3", label="Mean")]
    axes[0].legend(handles=handles, loc="lower right", fontsize=7)
    save(fig, "fp16-localization")


if __name__ == "__main__":
    dose_figure()
    localization_figure()
