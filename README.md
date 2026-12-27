# xo-null-audit: Sign-Preserving Empirical Nulls & Upstream PSF Filtering for TESS, Roman, and JWST

**Author:** Michael Jacobs, Qluu Lab (Los Angeles, CA)
**License:** MIT (code) / CC-BY-4.0 (papers & evaluation logs)
**Interactive Brief:** [michaelsamsonjacobs-cpu.github.io/xo-null-audit](https://michaelsamsonjacobs-cpu.github.io/xo-null-audit/)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/michaelsamsonjacobs-cpu/xo-null-audit/blob/main/xo_null_audit_colab_demo.ipynb) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25668122.svg)](https://doi.org/10.5281/zenodo.25668122)

![xo-null-audit verified tri-mission results across Roman WFI F146 and JWST NIRCam F277W](https://michaelsamsonjacobs-cpu.github.io/xo-null-audit/assets/xo_null_audit_hero_figure.png)

A lightweight, dependency-minimal open-science audit utility and tri-mission evaluation archive helping astronomers and data scientists catch one-sided false alarms and shrink human review queues when mining NASA TESS, Nancy Grace Roman Space Telescope (WFI), and JWST (NIRCam) datasets.

> **Scope Note:** This archive evaluates shift-and-stack null calibration and upstream detector hygiene. It does **not** dispute confirmed ground-verified TNO catalogs such as 2010 WD81 or MIT's 11 confirmed TESS TNOs (`arXiv:2611.18452`), which carry multi-year Pan-STARRS, ZTF, and Subaru astrometric arcs.

## Key Verified Findings

1. **Negated (`-z`) Null Blind Spot:** Across four independent Roman WFI F146 detectors (`PID 1083`: `wfi03`, `wfi07`, `wfi11`, `wfi15`), negated `-z` empirical nulls undercount real positive false alarms by **4.52x to 11.99x** (**20.52x** under `F1 drop-1` clipping). On unaligned JWST NIRCam F277W dithers (`PID 2736`), `-z` misses **>114x** of positive alignment spikes (`122` real / `114.2` scrambled null false tracks vs. `0` in `-z`), dropping to a `1.73x` skew after sky-aligned CR-rejected calibration.
2. **Upstream 3x3 PSF Filter (`F3`):** Applying a simple upstream 3x3 PSF core filter before shift-and-stack cuts Roman false alarms **39.0% to 49.1%** across all four detectors and shrinks 80%-recall review queues by **12.0x** (`12 -> 1` at `pf_SNR=4.2`) and **8.6x** (`275 -> 32` at `pf_SNR=3.5`), while improving recovery on ramp-flagged movers (`+4.6` to `+9.4 pp` at `5.0`).
3. **Five-Point TESS Vetting:** On 15 live NASA TESS SPOC 2-minute targets, five-point vetting caught and rejected our own `12.19 SDE` candidate peak on `HD 50554` (`11.5-12.8 sigma` centroid shift, single Sector 71 event) with `0/15` false exoplanets leaked.

### Cross-Detector Roman WFI Summary (`PID 1083`, F146)

| Detector / Variant | Negated `-z` (`z >= 6`) | Sign-Preserving Null | `-z` Undercount Ratio | Upstream `F3` Cut |
|---|---:|---:|---:|---:|
| **WFI03** (8 epochs, `B1` raw) | 30 | 359.6 +/- 23.1 | **11.99x** | **-46.5%** (192.4) |
| **WFI03** (8 epochs, `F1 drop-1`) | 3 | 61.6 +/- 7.8 | **20.52x** | Queue: `12 -> 1` (`SNR=4.2`) |
| **WFI07** (7 epochs, `B1` raw) | 150 | 957.8 +/- 46.8 | **6.39x** | **-44.6%** (530.5) |
| **WFI11** (6 epochs, `B1` raw) | 151 | 682.3 +/- 45.1 | **4.52x** | **-49.1%** (347.1) |
| **WFI15** (6 epochs, `B1` raw) | 125 | 700.4 +/- 40.9 | **5.60x** | **-39.0%** (427.3) |

## Quick Start

```bash
git clone https://github.com/michaelsamsonjacobs-cpu/xo-null-audit.git
cd xo-null-audit
pip install numpy scipy torch
python xo_null_audit.py --self-test
```

## Repository Contents & Full 64-Hex SHA-256 Checksums

```text
11a7e85edd3cce39d8fe4df76ccfe66b7179b0caf8d43f8fc2fa6bf4fa0a9f43  xo_null_audit.py
b8ea7d62bdcf4fa88e563090fb8e1527b36d9091a2dc80065c5ca73f5539f50c  data/roman_xo_upstream_dumo_ablation_results.json
190f4e27abe80f708affe1663cd98f3b9bb8d519ddce8ddf0f9bd58b7bd9beb3  data/track2_roman_multidetector_f3_exact.json
bab23c24574533937cf34114fd930691b6b9d9a6b5b8ad7290bd850e2da4adb2  data/track1_tess_exoplanet_xo_vetting.json
383a319e313a3e3b6fefebf68e0b2da2914066a21880c2a342d7f18034006fe7  data/track3_jwst_nircam_xo_audit.json
0ee1b8c71696711f91edccaa706afe8aadf3ac7167c31c1c6637560858ce257  data/roman_tess_v8_definitive_results.json
af07e386f5de6ab548b8dbb4a21c010c6df2744a98f80b76892a58d07db42345  paper/TriMission_Sensor_Hygiene_Roman_TESS_JWST_v10.pdf
323381a8773dbc666a6c9cdb7988ce8714356213a79614d68dc8a7164491b630  paper/Your_Null_Is_Lying_TESS_Roman_v8_Appendix.pdf
```

- `xo_null_audit.py` : Standalone sign-preserving empirical null & upstream 3x3 PSF audit tool (`--self-test` verified).
- `data/` : All 5 verified JSON evaluation logs from Roman WFI (`PID 1083`), JWST NIRCam (`PID 2736`), and TESS SPOC.
- `paper/TriMission_Sensor_Hygiene_Roman_TESS_JWST_v10.pdf` : Full tri-mission paper.
- `paper/Your_Null_Is_Lying_TESS_Roman_v8_Appendix.pdf` : Full statistical proof appendix (including all 7 Holm-Bonferroni paired block-bootstrap contrasts: `eps=4.5 vs CV Platt HGB`, `delta=-0.0553`, `p_H=0.007`; `pf_SNR=3.5` paired recall `p=0.057`, not significant at `alpha=0.05`; Chiron `4.5-10.2 px` mid-epoch offset).
- `paper/rnaas_roman_sign_preserving_nulls.tex` : Camera-ready *Research Notes of the AAS* (`RNAAS`) LaTeX submission.

## Citation

If you use `xo_null_audit.py` or the archived Roman/TESS/JWST empirical null benchmarks, please cite:

> Jacobs, M. (2026). *xo-null-audit: Sign-Preserving Empirical Nulls and Upstream PSF Filtering for Roman WFI, TESS, and JWST Moving-Object Stacking* (v1.0.1). Qluu Lab. Zenodo. https://doi.org/10.5281/zenodo.25668122 (Concept DOI: https://doi.org/10.5281/zenodo.25668121)
