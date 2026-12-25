# Experimental stress-strain benchmark

These three CSVs are unmodified copies of the `stressstrain` benchmark released by
Shojaee et al., **LLM-SR: Scientific Equation Discovery via Programming with Large
Language Models**, ICLR 2025, Section 3.1 and Appendix D.3.

- Paper: https://openreview.net/forum?id=m2nmp8P5in
- Release: https://github.com/deep-symbolic-mathematics/LLM-SR/tree/41c212312df6c16d936c9cb395356a62774c47e3/data/stressstrain
- Commit: `41c212312df6c16d936c9cb395356a62774c47e3`
- Original experimental dataset: B. S. Aakash, JohnPatrick Connors, and Michael D.
  Shields (2019), *Stress-strain data for aluminum 6061-T651 from 9 lots at 6
  temperatures under uniaxial and plane strain tension*, Data in Brief 25, 104085.
- Data DOI: https://doi.org/10.17632/rd6jm9tyb6.1
- Article DOI: https://doi.org/10.1016/j.dib.2019.104085
- Data license: **CC BY 4.0**, https://creativecommons.org/licenses/by/4.0/
  (identified in the source dataset and Appendix D of LLM-SR).
- LLM-SR repository license: MIT, included in `LLM-SR-LICENSE`. This does not replace
  the original data attribution or the data's CC BY 4.0 terms.

The original archive contains specimen-level experiments from multiple lots and
stress states. LLM-SR describes its benchmark as uniaxial tension across six
 temperatures; the supplied CSVs are its processed benchmark, not the complete
original archive. No additional synthetic observations or noise are added here.
The CSV checksums are recorded in `provenance.json` and verified by reproduce.py.

| Released file | Rows | Temperature coordinate |
|---|---:|---|
| train.csv | 2,161 | 0.066666667, 0.333333333, 0.5, 0.833333333, 1.0 |
| test_id.csv | 1,442 | same five values |
| test_ood.csv | 738 | 0.666666667 |

Columns are `strain,temp,stress`, already scaled in the release. The temperature
coordinates correspond to Celsius/300: 20, 100, 150, 250, 300 C, with 200 C held
out. This correspondence follows the CSV values and Appendix D.3/Figure 16. The
CSV/specification do not document the stress and strain normalization constants.
We retain those coordinates and do not infer MPa, physical strain or elastic moduli.
The few negative values near the origin are retained, not clipped.

No specimen, lot, replicate or curve identifiers are supplied. Consequently this
exercise cannot enforce specimen-disjoint evaluation or certify coverage on a new
specimen. The 200 C split is a held-out condition inside the observed temperature
range, not temperature extrapolation beyond 300 C.

Teaching adaptation: only `train.csv` is partitioned into fitting, calibration,
development and fresh final-calibration blocks. Original test files are unchanged.
Leave-one-temperature-out validation and uncertainty diagnostics are additions for
this assignment. Scores are not a reproduction of the paper's Table 1 protocol.
