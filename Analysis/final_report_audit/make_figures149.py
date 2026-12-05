"""Build the two main-study figures for the 149-feature matched-head experiment.

Canonical experiment artifacts are read-only. Output PDFs contain vector artwork.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2],
                    help="Repository containing the canonical Analysis directories.")
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "figures",
                    help="Directory for regenerated PDF/PNG figures and figure provenance.")
args = parser.parse_args()
REPO = args.repo_root.resolve()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
FIG = OUT
SOURCE = REPO / "Analysis/local_heads"
BLUE = "#315d78"
INK = "#27343e"
GRAY = "#62737e"
LIGHT = "#edf3f6"
LINE = "#98a8b2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white", "axes.unicode_minus": True,
})


def source_key(path):
    """Keep provenance portable, including when outputs are outside the checkout."""
    return (path.relative_to(REPO).as_posix() if path.is_relative_to(REPO)
            else "audit-output/" + path.name)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", metadata={"Creator": "Matplotlib", "Title": name, "CreationDate": None, "ModDate": None})
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def box(ax, xy, width, height, title, body, fill="white", body_size=8.5):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), width, height,
        boxstyle="round,pad=0.006,rounding_size=0.012", linewidth=.8,
        edgecolor=LINE, facecolor=fill))
    ax.text(x + width/2, y + height - .035, title, ha="center", va="top",
            fontsize=9.2, fontweight="bold", color=BLUE)
    ax.text(x + width/2, y + (height-.046)/2, body, ha="center", va="center",
            fontsize=body_size, linespacing=1.36)


def arrow(ax, start, end, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
        mutation_scale=10, linewidth=.9, color=GRAY, **kw))


def architecture():
    fig = plt.figure(figsize=(6.5, 4.45))
    ax = fig.add_axes([.025, .025, .95, .95])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.015, .98, "a  Frozen representation", fontsize=10, fontweight="bold", va="top")
    box(ax, (.02, .69), .27, .225, "Measured swap pair",
        "A:  … L … V …\nB:  … V … L …\nShared parent backbone", fill=LIGHT)
    box(ax, (.36, .69), .27, .225, "Frozen ProteinMPNN",
        "Backbone encoder\nSequence-conditioned\ndecoder", fill=LIGHT, body_size=8.4)
    box(ax, (.70, .69), .28, .225, "149 values per residue",
        "128 decoder values\n21 identity indicators", fill=LIGHT, body_size=8.6)
    arrow(ax, (.297, .802), (.352, .802))
    arrow(ax, (.637, .802), (.692, .802))
    ax.text(.155, .657, "Same length and composition", ha="center", fontsize=8, color=GRAY)
    ax.text(.665, .642, "Features are computed separately for A and B", ha="center", fontsize=8, color=GRAY)

    ax.text(.015, .59, "b  Trainable readout", fontsize=10, fontweight="bold", va="top")
    box(ax, (.02, .355), .22, .185, "Residue MLP",
        "149 → 64 → 64\nReLU activations", body_size=8.6)
    box(ax, (.30, .355), .42, .185, "Readout alternatives",
        "Whole-chain mean\n10-residue local mean\n4-head local attention → mean", body_size=8.2)
    box(ax, (.78, .355), .20, .185, "Scalar readout",
        "One score\nper arrangement", body_size=8.6)
    arrow(ax, (.247, .447), (.292, .447))
    arrow(ax, (.727, .447), (.772, .447))
    # A small repeated input label avoids an unreadable return arrow across the diagram.
    ax.text(.13, .322, "Input: frozen features", ha="center", fontsize=7.8, color=GRAY)
    ax.text(.545, .302, "Attention: 16 values per head, residual + layer normalization", ha="center", fontsize=7.5, color=GRAY)

    box(ax, (.02, .065), .29, .17, "Measured target",
        "Measured stability\ndifference between A and B", fill=LIGHT, body_size=8.3)
    box(ax, (.39, .065), .25, .17, "Training objective",
        "Pairwise ranking\nor squared-error regression", fill=LIGHT, body_size=8.1)
    box(ax, (.72, .065), .26, .17, "Paired prediction",
        "Difference between\nthe scores of A and B", body_size=8.3)
    arrow(ax, (.317, .15), (.382, .15))
    arrow(ax, (.713, .15), (.647, .15))
    arrow(ax, (.875, .348), (.85, .243))
    ax.text(.5, .012, "The same frozen model and learned scorer are applied to both arrangements.",
            ha="center", va="bottom", fontsize=8, color=GRAY)
    save(fig, "architecture149")


def family_comparison():
    per_family_path = SOURCE / "per_family.csv"
    summary_path = SOURCE / "results_summary.json"
    with per_family_path.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "test"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    contrast = next(r for r in summary["contrasts"]
                    if r["contrast"] == "validation_selected_ranking_head_minus_frozen")
    assert summary["selected_architectures"]["ranking"] == "local_attention"
    frozen = {r["hssp_family"]: r for r in rows if r["run_id"] == "frozen"}
    records = []
    for family in sorted(frozen):
        values = [r for r in rows if r["hssp_family"] == family
                  and r["run_id"].startswith("swap/ranking/local_attention/seed-")]
        assert len(values) == 3
        assert {int(r["run_id"].rsplit("-", 1)[1]) for r in values} == {137, 271, 409}
        delta = 100 * statistics.mean(float(r["accuracy"]) - float(frozen[family]["accuracy"])
                                     for r in values)
        assert math.isclose(delta, 100*contrast["family_mean_seed_differences"][family], abs_tol=1e-10)
        records.append(dict(family=family, difference_percentage_points=delta,
                            parents=int(frozen[family]["parents"]),
                            swaps=int(frozen[family]["count"])))
    overall = statistics.mean(r["difference_percentage_points"] for r in records)
    assert math.isclose(overall, contrast["difference_percentage_points"], abs_tol=1e-10)
    assert sum(r["swaps"] for r in records) == 885
    assert sum(r["parents"] for r in records) == 20
    lower, upper = contrast["interval_95_percentage_points"]

    fig = plt.figure(figsize=(6.5, 3.95))
    ax = fig.add_axes([.165, .185, .645, .71])
    ax.set(xlim=(-26, 21), ylim=(9.35, -.65))
    ax.axvline(0, color=LINE, linewidth=.9, zorder=1)
    ax.xaxis.grid(True, color="#e2e8ec", linewidth=.6)
    ax.set_axisbelow(True)
    for i, r in enumerate(records):
        value = r["difference_percentage_points"]
        ax.plot([0, value], [i, i], color=LINE, linewidth=1.3)
        ax.scatter(value, i, s=28, color=BLUE, edgecolors="white", linewidth=.5, zorder=3)
        ax.text(value + (1.05 if value >= 0 else -1.05), i, f"{value:+.2f}",
                ha="left" if value >= 0 else "right", va="center", fontsize=8.3)
        ax.text(1.16, i, f"{r['parents']} / {r['swaps']}", transform=ax.get_yaxis_transform(),
                ha="center", va="center", fontsize=8.5, clip_on=False)
    ax.axhline(7.65, color="#c9d3da", linewidth=.8, clip_on=False)
    ax.errorbar(overall, 8.55, xerr=[[overall-lower], [upper-overall]],
                fmt="D", markersize=5, color=INK, ecolor=INK, elinewidth=1.4,
                capsize=3, zorder=4)
    ax.text(1.16, 8.55, "20 / 885", transform=ax.get_yaxis_transform(),
            ha="center", va="center", fontsize=8.5, clip_on=False)
    ax.set_yticks(list(range(8)) + [8.55], [r["family"] for r in records] + ["Family mean"])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xticks([-20, -10, 0, 10, 20], ["−20", "−10", "0", "+10", "+20"])
    ax.tick_params(axis="x", length=3)
    ax.set_xlabel("Accuracy difference (percentage points)", labelpad=8, fontsize=9)
    for edge in ("left", "right", "top"):
        ax.spines[edge].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    fig.text(.165, .96, "Local-attention ranking minus frozen ProteinMPNN", fontsize=10,
             fontweight="bold", ha="left", va="top")
    ax.text(-.02, 1.035, "Family", transform=ax.transAxes, ha="right", fontsize=8.5, color=GRAY)
    ax.text(1.16, 1.035, "Parents / swaps", transform=ax.transAxes,
            ha="center", fontsize=8.3, color=GRAY)
    fig.text(.165, .035,
             f"Overall difference: {overall:+.2f} points.  Paired 95% interval: [{lower:+.2f}, {upper:+.2f}].",
             ha="left", fontsize=8.3, color=GRAY)
    save(fig, "family_accuracy149")
    return dict(family_values=records, overall_difference_percentage_points=overall,
                overall_interval_95_percentage_points=[lower, upper],
                family_uncertainty_intervals="Not calculated or displayed",
                source_sha256={source_key(p):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (per_family_path, summary_path)})


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    architecture()
    provenance = family_comparison()
    architecture_sources = [REPO / "Code/scorer/predictor.py",
                            REPO / "Code/scorer/local_heads.py",
                            SOURCE / "protocol.json", SOURCE / "validation_selection.json"]
    provenance["architecture_source_sha256"] = {
        source_key(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in architecture_sources}
    provenance["captions"] = {
        "architecture149": "The 149-feature matched scoring pipeline. Both arrangements share a parent backbone and amino-acid composition. Each residue combines 128 frozen ProteinMPNN decoder values with 21 residue-identity indicators. The trainable head applies a residue MLP followed by one of three readouts. Whole-chain mean uses all residues, while local mean and local attention use the two swapped sites and eight nearest same-chain neighbors. The attention variant applies four heads of width 16, a residual connection, and layer normalization before mean pooling. Each model uses the same scorer for both arrangements and is trained on their score difference with ranking or regression supervision. Evaluation averages predictions over eight shared decoding orders.",
        "family_accuracy149": "Family-level differences in arrangement-choice accuracy for the validation-selected 149-feature local-attention ranking scorer relative to frozen ProteinMPNN. Points average the three fitted seeds, with accuracy averaged across swaps within each parent and then across parents within each family. Positive values favor the learned scorer. Counts give parents and swaps per family. Family points are descriptive and have no uncertainty intervals. The diamond gives the equally weighted family mean, with its paired 95% interval from 10,000 resamples of the eight intact corrected components. The interval is conditional on the fitted seeds."
    }
    provenance["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (FIG / "figure_provenance149.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
