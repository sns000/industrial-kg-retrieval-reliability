# kg-retrieval-reliability

Reliability model, synthetic plant benchmark, and confidence-aware router for knowledge-graph retrieval in industrial maintenance.

This repository holds the code, data generators, and per-question results for the paper:

> S. Sankesha Narayana, "Predicting the Reliability of Knowledge-Graph Retrieval for Industrial Maintenance." (IEEE conference paper, under review.)

The paper treats graph-grounded retrieval as a series system and predicts its complete-evidence rate as a product of component reliabilities. It compares nine retrieval systems and a confidence-aware router (CAR) on two synthetic plants, five difficulty dials, and three held-out noise families, one of them learned from real maintenance work orders.

All plant data and questions are synthetic. No proprietary or employer data were used.

---

## Contents

```
kg-retrieval-reliability/
├── code/
│   ├── plantgen.py            plant, graph, question, and noise generators
│   ├── systems.py             all retrieval systems: BM25, TF-IDF, CharTF, Dense, Dense+BM25,
│   │                          BM25-T, TF-IDF+EF, Hybrid-R, CAR (+ ablations), CAR-v2, CAR-v3
│   ├── experiments.py         experiment driver, one stage per experiment
│   ├── run_all.sh             runs stages e1, e3, e5, cutoff, e7, e8
│   ├── run_rev2.sh            runs stages v3chk, e9, rc
│   ├── analysis_core.py       reliability model, Eq. (1) to (4): fit, predict, calibrate
│   ├── analysis_v2.py         E1 to E8 summaries
│   ├── calib_v2.py            repeated calibration study (OCR, typos)
│   ├── calib_v3.py            calibration on real text, resolver-only and all-factor
│   ├── coverage_v3.py         coverage, selective accuracy, risk-coverage (E11)
│   ├── rev2_facts.py          merges E9, E10, E11 into out2/paper_facts.json
│   ├── restore_results.py     restores the shipped results into out/ and out2/
│   ├── validate_*.py          validation layers (273 checks)
│   ├── run_validation.sh      runs all validation layers in order
│   ├── optional_contextual_dense.py   adds a contextual sentence encoder (needs internet)
│   ├── realnoise/
│   │   ├── variants.json      real-text noise table learned from MaintNorm
│   │   └── build_variants.py  rebuilds variants.json from the MaintNorm training split
│   ├── figures/               scripts that draw the paper's figures
│   └── out/                   trained intent classifier, tuned thresholds, frozen-code hashes
└── results/
    ├── per_question/          one row per question and system for every experiment (gzip CSV)
    └── summary/               paper_facts.json (every number in the paper), coverage.json,
                               validation_checks.csv, and the CSV files behind the figures
```

---

## Requirements

- Python 3.11 or later (tested with Python 3.13)
- Linux or macOS. On Windows, use WSL or Git Bash, because the run scripts are Bash scripts.
- About 2 GB of free memory. No GPU and no internet connection are needed, except for the optional contextual encoder.

---

## Setup

```bash
git clone https://github.com/<your-username>/kg-retrieval-reliability.git
cd kg-retrieval-reliability

python3 -m venv .venv
source .venv/bin/activate          # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt
```

The WordLlama embedding used by the Dense systems ships inside the `wordllama` package, so nothing is downloaded at run time.

All commands below are run from the `code/` folder:

```bash
cd code
```

---

## How to run

There are three levels. Start with the first; each later one takes longer and checks more.

### Option 1: Check the published results (about 1 minute)

Restores the shipped per-question results and runs every validation check against them.

```bash
python3 restore_results.py
bash run_validation.sh
```

Expected last line:

```
273 of 273 checks passed
```

What the checks cover:

| Layer | Checks | What it verifies |
|---|---|---|
| `validate_rev1.py` | 192 | Every number in the first revision, recomputed from the per-question results |
| `validate_rerun.py` | 8 | Re-runs one stored run from each of eight experiments from scratch and confirms identical per-question outcomes |
| `validate_extra.py` | 10 | Seed separation, thresholds, intent accuracy |
| `validate_rev2.py` | 63 | E9 to E11, CAR-v3, calibration on real text, and that `systems.py`, `plantgen.py`, and `variants.json` are unchanged since they were frozen before E9 |

To also check every number in the paper's text, export the paper to plain text and pass it in:

```bash
bash run_validation.sh paper.txt
```

### Option 2: Re-derive every number and figure from the results (about 6 minutes)

Recomputes all summaries, calibration studies, and coverage results from the per-question data, then validates them.

```bash
python3 restore_results.py
python3 analysis_v2.py
python3 calib_v2.py
python3 calib_v3.py
python3 coverage_v3.py
python3 rev2_facts.py
bash run_validation.sh
```

This rewrites `out2/paper_facts.json`. Every value matches the shipped file except the per-question latency (`ms`), which is machine-specific and not included in the shipped CSVs.

To draw the figures (PNG files are written to the current folder):

```bash
cd figures
python3 make_figs_v2.py      # Fig. 2 (dial sweeps) and earlier versions of the other figures
python3 make_figs_v3.py      # held-out noise, risk-coverage, and prediction figures (overwrites the earlier versions)
cd ..
```

`figures/fig1_architecture.tex` is the source of the architecture diagram (Fig. 1).

### Option 3: Re-run all experiments from scratch (about 2 to 3 hours on a 2-core laptop)

Regenerates every plant, question, and system output. Results are deterministic: each run uses a fixed seed, and `validate_rerun.py` confirms that re-run samples reproduce the shipped outputs exactly.

```bash
python3 restore_results.py       # provides e6cal_orig.pkl (see note below) and the out2/ starting files

# optional: retrain the intent classifier and re-tune the thresholds
# (reproduces the shipped out/intent.pkl and out/params.json)
python3 experiments.py train
python3 experiments.py tune

python3 experiments.py dev       # component rates for the reliability model (development seeds)
bash run_all.sh                  # E1, E3 (with E4 ablations), E5, fuzzy-cutoff check, E7, E8
python3 experiments.py e8v2      # CAR-v2 on fresh typo seeds
bash run_rev2.sh                 # E10 (v3chk), E9 (real text), E11 (rc)

python3 analysis_v2.py
python3 calib_v2.py
python3 calib_v3.py
python3 coverage_v3.py
python3 rev2_facts.py
bash run_validation.sh
```

Notes:
- Each stage writes `out/<stage>.pkl` and a progress log `log_<stage>.txt`.
- The driver uses 2 worker processes. Run times scale with the number of runs: E1 is the largest stage (500 runs, about 20 minutes).
- `e6cal_orig.pkl` is the single 50-question OCR calibration sample from the first version of the study. It is not regenerated by a re-run, so restore it first as shown.

### Experiment stages

| Stage | Experiment | Runs | Seeds |
|---|---|---|---|
| `train` | Intent classifier (Plant A only) | - | 1000 |
| `tune` | Confidence threshold θ and BM25-T threshold τ (Plant A) | - | 2000 to 2001 |
| `dev` | Component rates for the model, both plants | - | 2000 to 2001 |
| `e1` | E1 single-dial sweeps (also used by E2) | 500 | 3000+ |
| `e3` | E3 random multi-dial configurations, E4 ablations (also used by E2) | 60 | 4000+ |
| `e5` | E5 held-out OCR noise | 100 | 3000+ |
| `cutoff` | Fuzzy-cutoff sensitivity (development seeds) | 72 | dev |
| `e7` | E7 coupled failures | 100 | 6000+ |
| `e8` | E8 held-out typos, plus OCR (E6) and typo calibration pools | 180 | 3000+, 7000+, 7500+ |
| `e8v2` | CAR-v2 on fresh seeds | 260 | 8000+, 8500+ |
| `e9` | E9 held-out real maintenance text | 140 | 9000+, 9500+ |
| `v3chk` | E10 CAR-v3 checks (OCR, typos, designed dials) | 230 | 9200+, 9300+, 9700+ |
| `rc` | E11 coverage and risk-coverage sweeps | 168 | 9800+ |

Each run is one plant, one dial setting, and one seed, with 200 questions unless noted in the paper.

---

## Optional: contextual sentence encoder

The paper's dense baseline uses a static embedding (WordLlama). This script adds a contextual encoder from `sentence-transformers` and runs it against BM25 and Hybrid-R. It needs internet access the first time to download the model weights.

```bash
pip install sentence-transformers
python3 optional_contextual_dense.py                       # default: all-MiniLM-L6-v2
python3 optional_contextual_dense.py <model-name>          # any sentence-transformers model
```

Output: `out/contextual_dense_<model>.csv`.

---

## Optional: rebuild the real-text noise table

`realnoise/variants.json` is shipped, so this is only needed to audit how it was built. Download MaintNorm (https://github.com/nlp-tlp/maintnorm), then:

```bash
python3 realnoise/build_variants.py <path-to-maintnorm>/data/combined/train.norm
```

Only the training split is used. Note that `validate_rev2.py` checks that `variants.json` is unchanged since the code freeze, so a rebuilt file must be byte-identical to pass.

---

## Output files

| File | Contents |
|---|---|
| `out/<stage>.pkl` | Per-question results: plant, seed, dial settings, question family, system, resolved tag, intent, status, complete-evidence and wrong-asset flags, source lookups |
| `out2/paper_facts.json` | Every number reported in the paper |
| `out2/coverage.json`, `out2/coverage_by_level.csv`, `out2/risk_coverage.csv` | Coverage, selective accuracy, selective risk, correct abstention |
| `out2/e2_points.csv`, `out2/calib_points_*.csv`, `out2/e7_points.csv` | Predicted against observed points behind the model-accuracy results |
| `out2/validation_checks.csv` | Every validation check with the paper value, the recomputed value, and the tolerance |

---

## Data sources and licences

- All plants, assets, records, and questions are generated by `plantgen.py`.
- The real-text noise family is learned from MaintNorm: T. Bikaun, M. Hodkiewicz, and W. Liu, "MaintNorm: A corpus and benchmark model for lexical normalisation and masking of industrial maintenance short text," W-NUT 2024 (MIT licence). Only the derived variant table is included here.
- Code in this repository is released under the MIT licence (see `LICENSE`).

## Citation

If you use this code or benchmark, please cite the paper. GitHub's "Cite this repository" button uses `CITATION.cff`.

DOI: *to be added after the first release is archived on Zenodo.*

## Acknowledgment

As disclosed in the paper, Claude (Anthropic) was used to implement the experiment code, run the analyses, and produce the figures and tables. The author reviewed and verified the content and is responsible for it.
