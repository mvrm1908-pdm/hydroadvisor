# HydroAdvisor: Hydraulic Pump Leakage Classification & Maintenance Support

![HydroAdvisor app: a real held-out UCI test cycle with prediction, true class and input coverage](docs/figures/app_screenshot.png)

**Kurzfassung (Deutsch):** Prototyp aus meiner Masterarbeit: Klassifikation der inneren Leckage von Hydraulikpumpen (keine / schwach / stark) auf Basis von Prüfstandsdaten, Ableitung einer Instandhaltungsempfehlung und lokal betriebener Chat zur Erläuterung. Validiert ausschließlich auf einem öffentlichen Labordatensatz, kein Serienprodukt.

Prototype from my M.Sc. thesis *"A Conceptual Framework for Predictive Maintenance of Hydraulic Pumps Using Sensor-Based Condition Monitoring"* (FOM Hochschule Essen, 2026, grade 2.0).

It classifies hydraulic pump **internal leakage** (none / weak / severe) from test-rig sensor data, converts the result into a maintenance action (NORMAL / WATCH / CAUTION / URGENT), and offers a locally hosted LLM chat for explanations.

> **Status: research prototype.** Trained and tested on one public laboratory dataset. Not validated on field data and not intended for production use.

## What it does
1. **Feature pipeline (notebook):** 36 features from pressure, flow, motor power, temperature, vibration and efficiency channels, each mapped to a physical degradation mechanism (internal leakage, abrasive wear, cavitation, contamination).
2. **Classifiers:** Random Forest (deployed) and SVM-RBF (comparison).
3. **Decision logic (version 2):** health score = 100 × (1 − expected leakage severity), with severity = 0.35 × P(weak) + P(severe). If volumetric efficiency is measured, it adds 30 % (below 85 % = worn, above 93 % = healthy, from test-field practice). Four urgency tiers: NORMAL ≥ 75, WATCH ≥ 60, CAUTION ≥ 40, URGENT below. The thesis version (40 % system efficiency, 35 % inverse P(severe), 25 % vol. eff.) ignored weak leakage, counted system efficiency twice (it is already a model input) and filled a missing vol. eff. with 95 %; see `app/health.py`.
4. **Web app:** Flask backend + HTML frontend; optional chat via a local Mistral 7B model (Ollama). No cloud API, runs offline.

## Results (UCI dataset, 1,449 stable cycles, 290-cycle hold-out test set)
| Model | Weighted F1 | MCC | Inference / sample |
|---|---|---|---|
| Random Forest | 0.993 | 0.990 | 0.14 ms |
| SVM (RBF) | 0.962 | 0.943 | 0.05 ms |

5-fold CV (RF): weighted F1 0.991 ± 0.005. Removing all vibration features did not change test F1.

**Check for optimistic scores (blocked cross-validation).** Neighbouring cycles are almost identical, so a random split puts near-twins in both train and test. To measure this effect, consecutive cycles were grouped into blocks; a whole block goes either to training or to testing (5-fold StratifiedGroupKFold, pooled predictions, same RF settings):

| Split | Weighted F1 | MCC |
|---|---|---|
| Random 5-fold (as in thesis) | 0.991 | 0.987 |
| Blocks of 10 cycles | 0.982 | 0.973 |
| Blocks of 50 cycles | 0.924 | 0.885 |
| Blocks of 100 cycles | 0.911 | 0.868 |

**How to read these numbers:** the random split overstates performance by about 7 to 8 F1 points. With large blocks, F1 stays around 0.91, so the features still separate the leakage classes when near-identical cycles are kept apart. Large blocks also remove whole operating-condition combinations from training, so part of the drop reflects that harder generalisation, not only the split effect. All results come from one test rig; they show that the pipeline works on this benchmark, not how it would perform on real machines. See *Limitations*.

**Model fit check (blocked CV, blocks of 50 cycles).** Four model sizes were compared:

| Model size | Train F1 | Blocked test F1 | Gap |
|---|---|---|---|
| Very simple (depth 3) | 0.936 | 0.845 ± 0.059 | 0.091 |
| Simple (depth 6) | 0.992 | 0.903 ± 0.042 | 0.089 |
| Current model (depth 12) | 1.000 | 0.919 ± 0.052 | 0.081 |
| Unrestricted | 1.000 | 0.928 ± 0.047 | 0.072 |

No underfitting: simpler models score lower. No harmful overfitting: test F1 does not fall as the model grows. The gap stays at about 0.08 for every size, so it comes from differences between operating blocks, not from memorising training cycles. The unrestricted model is 0.009 better, which is well inside the fold spread, so the current model is kept.

**Maintenance tiers on the test set (health score v2):**

| True class | NORMAL | WATCH | CAUTION | URGENT |
|---|---|---|---|---|
| No leakage | 98 | 0 | 0 | 0 |
| Weak leakage | 0 | 81 | 14 | 1 |
| Severe leakage | 0 | 0 | 1 | 95 |

No severe-leakage cycle is shown as NORMAL. One weak-leakage cycle is shown as URGENT because the classifier predicted it as severe: a false alarm, which is the safer error direction.

## Run it
Requires **Python 3.10 to 3.12** (the pinned packages have no prebuilt Windows wheels for 3.13).
```bash
git clone https://github.com/mvrm1908-pdm/hydroadvisor.git
cd hydroadvisor
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python app/app.py                                   # open http://localhost:5000
```
Click one of the **"Try a real test cycle"** buttons to run the model on a real held-out cycle from the dataset (healthy, weak, severe, borderline). The result shows the true class next to the prediction. For manual input, the app reports how much of the decision rests on your measurements (input coverage) and warns below 60 %.
Optional chat: install [Ollama](https://ollama.com), run `ollama pull mistral` and keep `ollama serve` running. Without it, classification still works.

To reproduce training: download the dataset (see `data/README.md`) and run `notebooks/hydraulic_pm_pipeline.ipynb`.

## Repository structure
```
tools/       make_screenshot.py (recreates the README screenshot)
app/         Flask backend (app.py), frontend (index.html), feature descriptions
models/      trained Random Forest (36 features), SVM + scaler, label map, feature names
notebooks/   full pipeline: preprocessing, feature engineering, training, evaluation
docs/figures thesis figures (filter effect, feature importance, CV, confusion matrices …)
data/        download instructions (dataset not included)
```

## Limitations (known, documented)
- **One lab dataset:** fixed duty cycle, constant temperature, artificially induced leakage. No field validation.
- **Random split** on sequential cycles makes test scores optimistic: blocked cross-validation lowers weighted F1 from 0.991 to about 0.91 (see Results). The deployed model is still trained on the random split.
- **Vibration channel is sampled at 1 Hz**, too slow for bearing or cavitation frequency analysis; vibration features carry little information here.
- **Manual input, no live data yet:** the app is currently an assessment tool with manual input. The model expects 36 features computed per 60-second load cycle, not raw sensor readings; empty fields are filled with healthy-baseline values, which lowers confidence. The architecture is designed so the input form can be replaced by an automated pipeline (data acquisition → cycle segmentation → feature extraction → prediction per cycle). This is not yet implemented, and deployment on a new machine requires retraining or recalibration with that machine's data.
- **The chat** receives only the classification label, health score and urgency tier. It does not retrieve documents (no RAG yet) and can give generic answers.
- Health-score weights and tier thresholds are engineering choices checked against the test set (each true class lands in a sensible tier), not calibrated against maintenance cost data.

## Next steps
- Automated feature pipeline for live sensor data (e.g. OPC UA / MQTT input, cycle segmentation, per-cycle prediction)
- Per-prediction explanations (SHAP)
- Retrieval over maintenance documentation for the chat, evaluated against expert answers
- Automated tests

## Data credit
Helwig, N., Pignanelli, E., & Schütze, A. (2015). *Condition Monitoring of Hydraulic Systems* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CW21 (CC BY 4.0)

## Author
Malli Vardhan Nasina, mechanical design engineer (hydraulic pumps, test rigs), M.Sc. Industry 4.0 & Management · [LinkedIn](https://www.linkedin.com/in/mallivardhan-prabha-a7647a25b)
