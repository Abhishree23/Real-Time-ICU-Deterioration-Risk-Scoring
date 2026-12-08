# Research Notes — Kafka–Spark ICU Risk Prediction

These notes record (1) how the project actually works, based on reading the code, (2) where the
code differs from the README and plan, (3) how every number in the paper was produced, and (4) what
was *not* measured. The paper (`Research_Paper.docx` / `.pdf`) relies only on what is written here.

---

## 1. Project understanding (verified against source code)

| Component | File(s) | What the code actually does |
|---|---|---|
| Patient model | `generator/patient_state.py` | Per-patient baselines: HR ~ N(75,8) clip 55–95; SpO₂ = 100·Beta(50,2) clip 94–99.5; RR ~ N(16,2) clip 12–20; SBP ~ N(120,10) clip 100–145; DBP ~ N(75,7) clip 60–90. AR(1) step each second, φ = 0.85, σ = 0.8/0.25/0.35/1.2/0.8 (HR/SpO₂/RR/SBP/DBP). Hypoxia coupling: if SpO₂ < 93, RR target += 0.7·(93−SpO₂), HR target += 1.05·(93−SpO₂). Clamping ranges applied. |
| Scenarios | `generator/scenarios.py` | 4 scenarios (hypoxia, tachycardia, hypotension, sepsis_like), linear ramp → peak → linear recovery; durations and peak shifts in Table II of the paper. Start probability 0.001 per second when idle; 60–180 s cooldown afterwards. Label = 1 for the whole episode, including recovery. |
| Artifacts | `generator/artifacts.py` | 1 % of records: one vital set to null; 0.5 %: one vital replaced by an implausible spike. A 2 % late-arrival delay is *computed but discarded* by the producer (`rec_injected, _ = ...`), so late/out-of-order data is never produced. |
| Producer | `generator/producer.py` | One tick per second (÷ speed). JSON, key = patient_id, `acks=1`, `linger_ms=10`, `batch_size=32768`, flush every 10 ticks. Telemetry → `vitals-telemetry`; BP every 3–5 min (1–2 min during an episode) → `vitals-bp-events`. Ground truth appended to `data/ground_truth/ground_truth_labels.csv`. |
| Kafka | `config/kafka_server_kraft.properties`, `config/config.yaml` | Single KRaft node; topics 6 / 2 / 2 partitions, retention 1 h / 1 h / 6 h. |
| Streaming | `streaming/pipeline.py`, `window_aggregations.py`, `alert_rules.py`, `schemas.py` | `local[2]`, driver 1280 MB, 8 shuffle partitions; Kafka source `startingOffsets=latest`, `maxOffsetsPerTrigger=2000`; `from_json` with explicit schema; watermark 15 s; range filter; 30 s window / 10 s slide; mean/std/min/max and closed-form OLS slope; NEWS-style score from HR, SpO₂, RR, SBP; shock index, SpO₂/RR; **BP topic is never read** – SBP/DBP/MAP are constants 120/75/90; MLlib `PipelineModel.transform`; risk tiers 0.30/0.70; rule alerts. Three separate queries (console/update, Parquet/append partitioned by date, Kafka alerts/append), processing-time trigger 5 s. |
| ML | `ml/feature_pipeline.py`, `ml/train.py` | 18 features; median Imputer → VectorAssembler(keep) → StandardScaler(withStd). Patient split P0001–P0075 / P0076–P0100; inverse-frequency weights; LR (maxIter 30) and RF (40 trees, depth 6, seed 42); best by PR-AUC is saved. GBT is imported but never trained. If the feature lake is empty, it falls back to 3,000 generated rows whose std/slope columns are random numbers. |
| Shipped model | `ml/models/risk_pipeline_model` | Metadata shows **LogisticRegression** (not RandomForest as `config.yaml` says). Its training data is not in the repository. |
| Dashboard | `dashboard/app.py` | Streamlit; reads the 15 most recent Parquet files every 3 s; bed grid, patient drill-down. Does not read the Kafka alert topic. |

### Discrepancies between README/plan and code (the paper follows the code)
- README: Kafka 3.8.1, Python 3.9 → machine used: Kafka 4.3.1, Python 3.10.4.
- README/plan: BP stream joined to telemetry (“Option B”) → not implemented; BP defaults used.
- README: Parquet *alert* sink → not implemented (alerts go only to Kafka).
- README/plan: late arrivals, admission/discharge, lead-time evaluation, `ml/evaluate.py`, compaction script → not implemented.
- `config.yaml` `ml.model_type: RandomForest` is not read by any code; shipped model is LR.
- NEWS sub-scores are applied to continuous window means with integer band limits, so values that fall
  between bands (e.g. HR 130.5) score 0; only 4 of the 7 NEWS parameters are present.
- **Numerical flaw in the trend slope** (`window_aggregations.py`): the closed-form OLS uses raw Unix
  seconds (~1.79·10⁹). `nΣt² − (Σt)²` suffers catastrophic cancellation in double precision; a test
  with a perfect ramp of slope 0.5 gives a denominator of 0 instead of 67,425. In the streamed data
  about 76 % of windows have slope exactly 0 and the remainder are unreliable. Fix: centre `t` inside
  the window (t − min t) or use Spark SQL `regr_slope(y, t)`.

---

## 2. Why the dashboard showed no data on this laptop (fixed 2026-11-16)

The project was developed on a partner's laptop. Four environment problems stopped data from reaching
the dashboard here; all were reproduced in a scratch copy and fixed with small edits (left uncommitted):

1. `localhost` resolved to IPv6 `::1` first while Kafka listened only on `127.0.0.1` → `NoBrokersAvailable`
   / expired batches in kafka-python. Fix: `127.0.0.1:9092` in `config.yaml` and the broker properties.
2. Hard-coded partner paths (`C:\Users\chitr\...`, `C:\hadoop-3.4.1`) in `streaming/pipeline.py` and
   `ml/train.py`. Fix: use `HADOOP_HOME` from the environment and `sys.executable`.
3. Git `core.autocrlf=true` rewrote the MLlib metadata JSON with CRLF → Hadoop `.crc` checksum error
   when loading the model. Fix: restored LF files and added `.gitattributes` (`ml/models/** -text`).
4. Spark driver bound to an IPv6 link-local address → BlockManager registration hang. Fix:
   `spark.driver.host` / `bindAddress` = `127.0.0.1` (and `SPARK_LOCAL_IP`).

---

## 3. How the results were produced

All experiments ran on the user's laptop on 2026-11-16 using a *copy* of the fixed project (so the
tracked ground-truth CSV and data folders were not touched). Scripts are in `experiments/`:

| Script | Purpose |
|---|---|
| `stream_benchmark.py` | Runs the unmodified `streaming.pipeline.run_streaming_pipeline()` in-process, launches `generator.producer`, collects `StreamingQueryProgress` events every 5 s, samples CPU/RSS every 2 s (psutil), reads alert records from Kafka. |
| `run_all.sh` | The run matrix: main run N=100, T=5 s, 30 min; trigger sweep T = 2, 10, 15 s (N=100, 4 min); load sweep N = 25, 50, 200, 400 (T=5 s, 4 min). 60 s drain after each producer run. |
| `analyze_streaming.py` | Steady-state statistics (first 60 s excluded), Parquet latency = file mtime − window end, alert latency = Kafka timestamp − window end. |
| `ml_evaluation.py` | Uses the main run's Parquet feature lake + ground truth: evaluates the rule engine and the shipped LR as they ran online, retrains LR and RF exactly as `ml/train.py` does (in memory; the shipped model is not overwritten), computes window metrics, episode-level detection and scoring time. |
| `make_diagrams.py`, `make_result_figures.py` | All figures in `figures/`. |
| `make_paper_numbers.py` | Converts result files into the numbers inserted in the paper (no hand-typed metrics). |
| `build/build_paper.js`, `build/docx_to_pdf.ps1` | Build the Word document (docx-js) and export the PDF with Microsoft Word. |

Raw outputs: `experiments/results/` (summaries, per-batch progress CSVs, latency CSVs, ML metrics,
per-window test scores).

Raw per-run files (progress events, resource samples, alert records, producer logs, meta) are kept in
`experiments/raw_runs/`; the main run's ground truth is `raw_runs/main_n100_t5/ground_truth_labels.csv.gz`.

---

## 4. Verified results (all from runs on 2026-11-16/17; generated into `experiments/results/paper_numbers.json`)

**Environment:** ASUS VivoBook X421IAY, AMD Ryzen 7 4700U (8 cores, 2.0 GHz base), 8 GB RAM (7.4 GiB
usable), 512 GB NVMe SSD, Windows 11 Home; Temurin JDK 17.0.20; Kafka 4.3.1 KRaft (heap 512 MB);
PySpark 3.5.3 + spark-sql-kafka 3.5.3; Python 3.10.4; kafka-python 2.0.2. Other apps were open
(≈ 6.6 GB of RAM in use on average).

**Dataset (main run, N = 100, T = 5 s, 30 min):** 179,000 labelled ticks (8.6 % positive); 17,900 scored
windows (10.5 % positive, 8.5 : 1 imbalance); 27 % of windows contain ≥ 1 null; 29.4 readings/window;
128 episodes (36 hypoxia, 32 tachycardia, 31 hypotension, 29 sepsis-like), median 114 s. Split:
13,425 train windows (1,390 pos.) / 4,475 test windows (491 pos.). SBP is constant (1 distinct value).

**Window-level results, 25 test patients**

| Scorer | Prec. | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Rule engine (NEWS score for AUC) | 1.000 | 0.318 | 0.482 | 0.823 | 0.644 |
| Shipped LR, p ≥ 0.5 | 0.465 | 0.837 | 0.598 | 0.923 | 0.842 |
| Shipped LR, p ≥ 0.7 | 0.836 | 0.760 | 0.796 | 0.923 | 0.842 |
| Retrained LR, p ≥ 0.5 | 0.756 | 0.847 | 0.799 | 0.958 | 0.893 |
| Retrained RF, p ≥ 0.5 | 0.912 | 0.890 | 0.901 | 0.970 | 0.942 |
| Retrained RF, p ≥ 0.7 | 0.990 | 0.835 | 0.906 | 0.970 | 0.942 |

Confusion matrices (TN/FP/FN/TP): rule 3984/0/335/156; shipped LR 3511/473/80/411; LR 3850/134/75/416;
RF 3942/42/54/437. Shipped LR over all 100 patients: precision 0.380, recall 0.840.
RF top features: shock_index 0.262, hr_std 0.234, hr_mean 0.113, rr_std 0.097, news_score 0.094;
slopes together 0.005; BP features 0.000. Scoring 100 windows: RF 188 ms, LR 197 ms, shipped LR 152 ms
(median, mostly Spark job overhead). Training time: LR 20.4 s, RF 28.5 s.

**Episode level (30 test episodes fully observed):** rule engine detected 17 (hypoxia 9/9, sepsis-like 6/8,
tachycardia 2/5, hypotension 0/8), median delay 46 s (event time from onset to end of first positive
window). All ML scorers detected 30/30; median delay RF 15 s, LR 19 s, shipped LR (HIGH) 29 s. Adding the
median pipeline latency (36.7 s), an RF warning is stored ≈ 51 s after onset.

**Streaming (N = 100)**

| Metric | T = 2 s | T = 5 s | T = 10 s | T = 15 s |
|---|---|---|---|---|
| Produced / consumed (rec/s) | 98.3 / 99.4 | 99.1 / 99.2 | 98.3 / 99.5 | 98.6 / 99.0 |
| Batch execution, mean (s) | 9.1 | 9.0 | 7.4 | 6.2 |
| Batch interval, mean (s) | 9.1 | 9.0 | 9.9 | 15.0 |
| Event→Parquet latency p50 / p95 (s) | 37.2 / 41.7 | 36.7 / 41.4 | 36.1 / 37.2 | 44.7 / 51.7 |
| Event→alert latency p50 (s) | 36.7 | 37.8 | 38.8 | 48.9 |
| Max Kafka lag | 0 | 0 | 0 | 0 |
| Spark JVM CPU (% core) / RSS (MB) | 78 / 562 | 72 / 706 | 72 / 762 | 59 / 945 |

Latency model: L ≈ 15 s watermark + I + u + E (0 ≤ u < I); with I ≈ E ≈ 9 s → 33–42 s, measured 30.6–43.7 s.
Phase breakdown per Parquet batch (T = 5 s): addBatch 8.36 s, of which state-store commit 2.55 s;
WAL commit 0.29 s; offset commit 0.29 s. Console and alert queries: 9.0 s per batch each (duplicated work).
No rows were dropped by the watermark. 588 alerts in 30 min (364 SEVERE_HYPOXIA, 154 SHOCK_RISK, 70 TACHYPNEA).

**Load sweep (T = 5 s)**

| N | Produced | Consumed | Exec (s) | Lag max | Latency p50 (s) |
|---|---|---|---|---|---|
| 25 | 24.6 | 24.7 | 8.9 | 0 | 36.5 |
| 50 | 49.2 | 49.7 | 9.0 | 0 | 37.6 |
| 100 | 99.1 | 99.2 | 9.0 | 0 | 36.7 |
| 200 | 196.6 | 198.7 | 9.4 | 82 | 36.8 |
| 400 | 338.5 | 213.4 | 9.3 | 7,263 | 128.4 |

At N = 400: Spark consumption = 2000 offsets / 9.4 s interval (1,998 rows/batch); Spark JVM 117 % of a core
(200 % available); generator could not keep 1 Hz (peak 106 % of a core); machine CPU 81 %.

**Resources (main run, mean):** Spark JVM 72 % of a core (peak 178 %), 706 MB RSS (peak 1,086 MB); Kafka JVM
3 %, 92 MB; producer 3 %, 15 MB; PySpark driver 2 %, 14 MB; whole machine 51 % CPU.

---

## 5. What was *not* measured or is not claimed
- No real patient data; all data are simulated (no clinical validity is claimed).
- No multi-node cluster, no replication, no failure/recovery experiment.
- No late or out-of-order data (generator does not emit it).
- No BP-dependent behaviour (BP stream not consumed).
- GBT, deep models, and threshold tuning were not evaluated.
- Each configuration was run once; no confidence intervals across repeated runs.

## 6. Venue notes (checked 2026-11-16; compliance is *not* claimed)
- **Confluence 2027 (Amity, IEEE Xplore):** CMT submission by 4 Dec 2026; 5–6 pages (extra pages
  chargeable up to 8); double-blind review (remove the author block before submitting); plagiarism < 10 %
  and "No AI plagiarism"; a Healthcare Informatics track is listed. Official Word/LaTeX template on the site.
- **CSNT 2027 (IEEE CPS):** 2-column IEEE format, 4–8 pages (6 included in fee), .doc or .pdf, EDAS.
- **RAMA 2026 (NSUT):** abstract-first submission via CMT with its own Word/LaTeX template; abstract
  deadline listed as 21 Nov 2026.
- The paper uses a generic IEEE-style A4 two-column layout (Times New Roman 10 pt, 88.6 mm columns).
  Before submission, paste the content into the venue's official template.
