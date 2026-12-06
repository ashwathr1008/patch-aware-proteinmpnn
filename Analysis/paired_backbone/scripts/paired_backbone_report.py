#!/usr/bin/env python
"""Diagnostics and figures for the paired backbone comparison.

Reads the scored per-pair table and the existing structural geometry; adds the
exact McNemar test on discordant decisions, the pair-weighted view alongside the
family-balanced one, the family concentration behind the displacement split, and
the AlphaFold2-confidence confound check. Writes diagnostics.json and figures.
"""
import argparse, collections, csv, json, random, statistics
from math import comb
from pathlib import Path

REPO_METRICS = Path(__file__).resolve().parent / 'checkout/patch-aware-proteinmpnn/Analysis/local_heads'
if not REPO_METRICS.exists():
    REPO_METRICS = Path(__file__).resolve().parents[2] / 'local_heads'
import sys
sys.path.insert(0, str(REPO_METRICS))
import local_metrics as LM  # the repo's percentile, so every interval here matches

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HELPED, HURT, INK, GRID = '#257de0', '#dc3c3d', '#303030', '#d8d8d8'
FAINT = '#f2f2f2'
DRAWS, SEED = 10000, 137


def mcnemar_exact(b, c):
    """Two-sided exact test on the discordant decisions only."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def spearman(x, y):
    def ranks(v):
        s = sorted(range(len(v)), key=lambda i: v[i])
        r, i = [0.0] * len(v), 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
                j += 1
            for k in range(i, j + 1):
                r[s[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    a, b = ranks(x), ranks(y)
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** .5
    return num / den if den else float('nan')


def balanced_by_family(rows, key):
    """Pairs within parent, parents within family; one accuracy per family."""
    byf = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        byf[r['hssp_family']][r['parent_id']].append(r)
    out = {}
    for f, parents in byf.items():
        out[f] = statistics.mean(
            statistics.mean(1.0 if r[key] == 'correct' else 0.5 if r[key] == 'tie' else 0.0
                            for r in g)
            for g in parents.values())
    return out


def paired_interval(fixed, variant, draws=DRAWS, seed=SEED):
    fams = sorted(set(fixed) & set(variant))
    rng = random.Random(seed)
    vals = []
    for _ in range(draws):
        p = rng.choices(fams, k=len(fams))
        vals.append(statistics.mean(variant[f] for f in p)
                    - statistics.mean(fixed[f] for f in p))
    vals.sort()
    return LM.percentile(vals, .025), LM.percentile(vals, .975), vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', required=True)
    ap.add_argument('--result', required=True)
    ap.add_argument('--geometry', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--figures', required=True)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.table)))
    result = json.load(open(a.result))
    geo = {p['pair_id']: p for p in json.load(open(a.geometry))['pairs']}
    figs = Path(a.figures)
    figs.mkdir(parents=True, exist_ok=True)

    lo = [r for r in rows if r['similar_backbone_subset'] == 'True']
    hi = [r for r in rows if r['similar_backbone_subset'] == 'False']

    def raw(rs, key):
        return statistics.mean(1.0 if r[key] == 'correct' else 0.5 if r[key] == 'tie' else 0.0
                               for r in rs)

    subsets = {}
    for name, rs in (('all_pairs', rows), ('similar_backbone_<=0.5A', lo),
                     ('higher_displacement_>0.5A', hi)):
        fx, vr = balanced_by_family(rs, 'fixed_verdict'), balanced_by_family(rs, 'variant_verdict')
        c = collections.Counter((r['fixed_verdict'], r['variant_verdict']) for r in rs)
        resc, lost = c[('wrong', 'correct')], c[('correct', 'wrong')]
        low, high, _ = paired_interval(fx, vr)
        counts = collections.Counter(r['hssp_family'] for r in rs)
        subsets[name] = {
            'pairs': len(rs), 'families': len(fx),
            'pair_weighted_fixed': raw(rs, 'fixed_verdict'),
            'pair_weighted_variant': raw(rs, 'variant_verdict'),
            'pair_weighted_difference_pp': 100 * (raw(rs, 'variant_verdict') - raw(rs, 'fixed_verdict')),
            'family_balanced_fixed': statistics.mean(fx.values()),
            'family_balanced_variant': statistics.mean(vr.values()),
            'family_balanced_difference_pp': 100 * (statistics.mean(vr.values())
                                                    - statistics.mean(fx.values())),
            'family_balanced_interval_pp': [100 * low, 100 * high],
            'rescued': resc, 'lost': lost,
            'decisions_changed': resc + lost,
            'mcnemar_exact_two_sided_p': mcnemar_exact(resc, lost),
            'per_family': {f: {'pairs': counts[f], 'fixed': fx[f], 'variant': vr[f],
                               'difference_pp': 100 * (vr[f] - fx[f])} for f in sorted(fx)},
        }

    # how concentrated is the displacement-split result?
    hf = subsets['higher_displacement_>0.5A']['per_family']
    gain = [f for f, v in hf.items() if v['difference_pp'] > 0]
    concentration = {
        'families_with_a_positive_shift': sorted(gain),
        'their_pairs': sum(hf[f]['pairs'] for f in gain),
        'subset_pairs': len(hi),
        'their_share_of_pairs': sum(hf[f]['pairs'] for f in gain) / len(hi) if hi else None,
        'their_share_of_family_balanced_weight': len(gain) / len(hf) if hf else None,
        'smallest_contributing_family_pairs': min((hf[f]['pairs'] for f in gain), default=None),
    }

    # interaction: is the gain larger at high displacement than at low?
    fxl, vrl = balanced_by_family(lo, 'fixed_verdict'), balanced_by_family(lo, 'variant_verdict')
    fxh, vrh = balanced_by_family(hi, 'fixed_verdict'), balanced_by_family(hi, 'variant_verdict')
    fams = sorted(set(fxl) & set(fxh) & set(vrl) & set(vrh))
    rng = random.Random(SEED)
    inter = []
    for _ in range(DRAWS):
        p = rng.choices(fams, k=len(fams))
        inter.append((statistics.mean(vrh[f] for f in p) - statistics.mean(fxh[f] for f in p))
                     - (statistics.mean(vrl[f] for f in p) - statistics.mean(fxl[f] for f in p)))
    inter.sort()
    ilo, ihi = LM.percentile(inter, .025), LM.percentile(inter, .975)
    interaction = {
        'estimate_pp': 100 * ((statistics.mean(vrh[f] for f in fams) - statistics.mean(fxh[f] for f in fams))
                             - (statistics.mean(vrl[f] for f in fams) - statistics.mean(fxl[f] for f in fams))),
        'bootstrap_mean_pp': 100 * statistics.mean(inter),
        'interval_pp': [100 * ilo, 100 * ihi],
        'excludes_zero': not (ilo <= 0 <= ihi),
    }

    # confound: does supplying each sequence its own backbone import AF2 confidence?
    keyed = [r for r in rows if r['pair_id'] in geo]
    dplddt = [geo[r['pair_id']]['patch_plddt_A'] - geo[r['pair_id']]['patch_plddt_B'] for r in keyed]
    qf = [float(r['q_fixed']) for r in keyed]
    qv = [float(r['q_variant']) for r in keyed]
    confound = {
        'pairs': len(keyed),
        'spearman_q_fixed_vs_patch_plddt_difference': spearman(qf, dplddt),
        'spearman_q_variant_vs_patch_plddt_difference': spearman(qv, dplddt),
        'spearman_score_change_vs_patch_plddt_difference':
            spearman([v - f for v, f in zip(qv, qf)], dplddt),
        'spearman_q_variant_vs_q_fixed': spearman(qv, qf),
        'median_absolute_q_fixed': statistics.median(abs(v) for v in qf),
        'median_absolute_q_variant': statistics.median(abs(v) for v in qv),
        'fixed_sign_follows_more_confident_endpoint':
            sum(1 for q, d in zip(qf, dplddt) if (q > 0) == (d > 0)) / len(keyed),
        'variant_sign_follows_more_confident_endpoint':
            sum(1 for q, d in zip(qv, dplddt) if (q > 0) == (d > 0)) / len(keyed),
        'note': ('Both arms score the same sequences, so some coupling to AlphaFold2 '
                 'confidence is expected from sequence plausibility alone. The '
                 'comparison of interest is that the variant arm roughly doubles it.'),
    }

    diagnostics = {'subsets': subsets, 'displacement_split_concentration': concentration,
                   'interaction_high_minus_low_displacement': interaction,
                   'alphafold2_confidence_confound': confound,
                   'bootstrap': {'draws': DRAWS, 'seed': SEED, 'unit': 'intact HSSP family, paired'}}
    json.dump(diagnostics, open(a.out, 'w'), indent=1)

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#9a9a9a',
                         'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'figure.dpi': 200})

    # ---- figure 1: the paired contingency ----
    t = result['paired_table']
    cells = [[t['fixed_correct__variant_correct'], t['fixed_correct__variant_wrong']],
             [t['fixed_wrong__variant_correct'], t['fixed_wrong__variant_wrong']]]
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    labels = [['both succeed', 'lost by switching'], ['rescued by switching', 'both fail']]
    faces = [[FAINT, HURT], [HELPED, FAINT]]
    inks = [[INK, 'white'], ['white', INK]]
    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j, 1 - i), .96, .96, facecolor=faces[i][j],
                                       edgecolor='white', linewidth=2))
            ax.text(j + .48, 1 - i + .62, f'{cells[i][j]}', ha='center', va='center',
                    fontsize=19, color=inks[i][j], fontweight='bold')
            ax.text(j + .48, 1 - i + .26, labels[i][j], ha='center', va='center',
                    fontsize=8, color=inks[i][j])
    ax.set_xlim(-.02, 2.0)
    ax.set_ylim(-.02, 2.0)
    ax.set_xticks([.48, 1.48])
    ax.set_xticklabels(['variant-specific\ncorrect', 'variant-specific\nwrong'])
    ax.set_yticks([1.48, .48])
    ax.set_yticklabels(['fixed\ncorrect', 'fixed\nwrong'])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    p = subsets['all_pairs']
    ax.set_title('Changing only the backbone moves '
                 f"{p['decisions_changed']} of {p['pairs']} decisions\n"
                 f"net family-balanced change {p['family_balanced_difference_pp']:+.2f} pp, "
                 f"McNemar p = {p['mcnemar_exact_two_sided_p']:.2f}",
                 fontsize=9.5, loc='left', pad=10)
    fig.tight_layout()
    fig.savefig(figs / 'paired_contingency.png', bbox_inches='tight')
    plt.close(fig)

    # ---- figure 2: per-family difference, whole cohort ----
    pf = subsets['all_pairs']['per_family']
    order = sorted(pf, key=lambda f: pf[f]['difference_pp'])
    vals = [pf[f]['difference_pp'] for f in order]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ci = subsets['all_pairs']['family_balanced_interval_pp']
    ax.axvspan(ci[0], ci[1], color=GRID, alpha=.45, zorder=0,
               label='95% interval on the mean')
    ax.axvline(0, color='#8a8a8a', lw=1, zorder=1)
    y = np.arange(len(order))
    ax.barh(y, vals, color=[('#9a9a9a' if v == 0 else (HELPED if v > 0 else HURT)) for v in vals], height=.62, zorder=2)
    for i, (f, v) in enumerate(zip(order, vals)):
        off = 0.6 if v > 0 else -0.6
        ax.text(v + off, i, f'{v:+.1f}', va='center',
                ha='left' if v > 0 else 'right', fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{f}  (n={pf[f]['pairs']})" for f in order], fontsize=8)
    ax.set_xlabel('variant-specific minus fixed, family-balanced (percentage points)')
    ax.set_xlim(min(vals) - 4, max(vals) + 4)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    ax.set_title('No family-balanced gain overall, and families disagree in direction',
                 fontsize=9.5, loc='left')
    fig.tight_layout()
    fig.savefig(figs / 'per_family_difference.png', bbox_inches='tight')
    plt.close(fig)

    # ---- figure 3: where the displacement-split result comes from ----
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.axhline(0, color='#8a8a8a', lw=1, zorder=1)
    for f, v in hf.items():
        d = v['difference_pp']
        ax.scatter(v['pairs'], d, s=78, zorder=3,
                   color='#9a9a9a' if d == 0 else (HELPED if d > 0 else HURT),
                   edgecolor='white', linewidth=1.5)
        ax.annotate(f, (v['pairs'], v['difference_pp']), textcoords='offset points',
                    xytext=(0, 11 if v['difference_pp'] >= 0 else -16),
                    ha='center', fontsize=7.5, color=INK)
    ax.set_xscale('log')
    ax.set_xlabel('pairs in the family (log scale)')
    ax.set_ylabel('variant-specific minus fixed (pp)')
    ax.set_ylim(-34, 52)
    ax.spines[['top', 'right']].set_visible(False)
    s = subsets['higher_displacement_>0.5A']
    ax.set_title('Higher-displacement subset: every positive shift sits in a small family\n'
                 f"balanced {s['family_balanced_difference_pp']:+.2f} pp "
                 f"[{s['family_balanced_interval_pp'][0]:+.1f}, "
                 f"{s['family_balanced_interval_pp'][1]:+.1f}] but pair-weighted only "
                 f"{s['pair_weighted_difference_pp']:+.2f} pp",
                 fontsize=9.5, loc='left')
    fig.tight_layout()
    fig.savefig(figs / 'displacement_split.png', bbox_inches='tight')
    plt.close(fig)

    # ---- figure 4: the AlphaFold2 confidence confound ----
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, q, nm, key in ((axes[0], qf, 'fixed backbone', 'fixed'),
                           (axes[1], qv, 'variant-specific backbones', 'variant')):
        ax.axhline(0, color=GRID, lw=1)
        ax.axvline(0, color=GRID, lw=1)
        ax.scatter(dplddt, q, s=5, alpha=.3, color='#5a5a5a', linewidth=0)
        r = confound[f'spearman_q_{key}_vs_patch_plddt_difference']
        ax.set_title(f'{nm}\nSpearman rho = {r:+.2f}', fontsize=9)
        ax.set_xlabel('patch pLDDT, A minus B')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('score q (positive prefers A)')
    fig.suptitle('Giving each sequence its own predicted backbone roughly doubles the\n'
                 'coupling between the score and AlphaFold2 confidence',
                 fontsize=9.5, x=.02, ha='left')
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(figs / 'confidence_confound.png', bbox_inches='tight')
    plt.close(fig)

    print(json.dumps({k: v for k, v in diagnostics.items() if k != 'subsets'}, indent=1)[:1600])
    for n, s in subsets.items():
        print(f"\n{n}: n={s['pairs']} balanced {100*s['family_balanced_fixed']:.2f}% -> "
              f"{100*s['family_balanced_variant']:.2f}% "
              f"({s['family_balanced_difference_pp']:+.2f} pp, "
              f"CI [{s['family_balanced_interval_pp'][0]:+.2f}, "
              f"{s['family_balanced_interval_pp'][1]:+.2f}]) | pair-weighted "
              f"{s['pair_weighted_difference_pp']:+.2f} pp | rescued {s['rescued']} "
              f"lost {s['lost']} | McNemar p={s['mcnemar_exact_two_sided_p']:.3f}")
    print(f"\nwrote {a.out} and 4 figures to {figs}")


if __name__ == '__main__':
    main()
