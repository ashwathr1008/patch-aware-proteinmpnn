Predicting Stability Effects of Residue Arrangement with ProteinMPNN
Final project report, 02-741 Generative AI for Biomedicine

BUILD
Open main.tex as the main document. The source uses the supplied preprint class,
XeLaTeX, natbib, and BibTeX. It does not require Biber.

Verified build with Tectonic 0.17.0:
    tectonic main.tex

With a standard TeX installation:
    xelatex main.tex
    bibtex main
    xelatex main.tex
    xelatex main.tex

The included main.bbl preserves the resolved bibliography. The figures are
vector PDFs. No external figure generation is required to compile the report.

REPOSITORY MAINTENANCE
The editable source is tracked in Documentation/Final_Report/source.
From the repository root, rebuild the delivered PDF and archive with:
    python Documentation/Final_Report/build.py --date YYYY-MM-DD --tectonic /path/to/tectonic
Verify source/archive agreement and evidence checksums without compiling:
    python Documentation/Final_Report/build.py --check
The script requires the repository. The standalone archive compiles directly
with the TeX commands above. Temporary build files are not included in the ZIP.

NUMERICAL SUPPLEMENT
supplementary/all_heads_vs_frozen.csv contains the full-precision paired
comparisons for all 12 configurations on the same screened 885 test swaps.
Its matching JSON records the analysis settings, source hashes, and checks.
These comparisons were recomputed from saved predictions. They did not require
new model training or inference. Original primary comparisons are distinguished
from retrospective secondary comparisons in the table.

The main_* files preserve the canonical 149-feature experiment summaries,
validation selection, parent/family metrics, subgroups, and protocol. The
ablation173_* files retain the exploratory 173-feature extension.
Accuracy in those canonical files is a fraction where labeled as such. The
all-head table reports accuracy and accuracy differences in percentage points.
regression149_vs_zero.csv and its matching details JSON contain the additional
retrospective paired MAE comparisons with the zero-change predictor.
evaluation_parity149.json records coverage of every substantive evaluation type
used for the 173-feature models. No new training or inference was required.
The separate 1,500-pair, cross-validation, and expanded-mixed experiments in
Appendix C use their own cohorts and reference predictions.

The af2_* files preserve the saved per-pair geometric measurements, directional
comparisons, sensitivity analyses, and the descriptive summary behind Section 4.3.
The 111/443 observation is pair weighted and descriptive. It concerns predicted
local backbone geometry, not experimentally established structural invariance.
The raw AlphaFold2 coordinate/confidence outputs are not included in this archive.
The mixed_* files document the separate expanded-training comparison in Appendix
C.2, whose matched frozen reference is 72.87% rather than the main study's 74.61%.

The paired_backbone_* files support Section 4.4 and Appendix C.4. This matched
885-pair experiment averages the three AlphaFold2 seed scores before assigning
preferences, unlike the main learned-head mean-of-seed-metrics convention.
The sidechain_fit_* files support Section 5.5 and Appendix C.5. The primary
clash analysis uses 556 pairs selected by median direct patch RMSD <=0.5 Angstrom,
a different criterion from the 443-pair internal-distance subset. The report
uses the clash endpoint only. Saved secondary outputs are retained for provenance
and are not additional validated conclusions. The repository analysis guides
document verification scope and upstream raw-data requirements.

Code, predictions, configurations, and checkpoint registries:
https://github.com/ashwathr1008/patch-aware-proteinmpnn
Canonical main experiment commit: 1ee46abf130c03ba5278aea6da155162c168a45c
Main 149-feature analysis directory: Analysis/local_heads
Exploratory feature-extension directory: Analysis/swap173

supplementary/provenance.json records archive member hashes and repository evidence
paths and hashes. The report manifest in the repository records the PDF/ZIP hashes.
fig/figure_provenance149.json records the evidence used to construct the figures.
