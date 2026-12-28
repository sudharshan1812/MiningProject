# LithoRisk: Drilling Risk From the Rock and the Machine Together

![Language](https://img.shields.io/badge/Python-3.13%2B-blue) ![Models](https://img.shields.io/badge/models-XGBoost%20%7C%20LightGBM%20%7C%20Random%20Forest%20%7C%20LSTM-orange) ![Data](https://img.shields.io/badge/data-FORCE%202020%20%2B%20AI4I%202020-green) ![Web](https://img.shields.io/badge/web-runs%20in%20the%20browser-purple) ![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey)

LithoRisk is a machine learning project that estimates how risky a drilling operation is. It predicts the rock type from well logs, predicts the chance of machine failure from sensor readings, and then combines both into one score from 0 to 1. **The same machine setting can be safe in soft rock and dangerous in hard rock, so LithoRisk scores the two together.**

The score comes with a level (LOW, MODERATE, HIGH or CRITICAL), the parts it is made of, and a ranked list of actions that would lower it. It runs in the terminal and as an interactive calculator on the web.

**Live demo:** https://lithorisk.vercel.app

![The risk calculator showing hard rock with a failing machine at 0.848, CRITICAL](docs/screenshot.jpg)

> This is a research prototype built by a three-person student team. It is not a certified safety system and must not be used to run real equipment.

## Table of Contents

- [Problem Statement](#problem-statement)
- [Our Solution](#our-solution)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Datasets](#datasets)
- [How the Risk Score Is Calculated](#how-the-risk-score-is-calculated)
- [Results](#results)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Command-Line Usage](#command-line-usage)
- [Retraining the Models](#retraining-the-models)
- [Example Use Case](#example-use-case)
- [Checks](#checks)
- [Security and Data Privacy](#security-and-data-privacy)
- [Limitations and Future Enhancements](#limitations-and-future-enhancements)
- [Contributing](#contributing)
- [License](#license)

## Problem Statement

Drilling risk is usually looked at from two separate sides:

- **Geology:** well logs are used to work out which rock is below the ground.
- **Machine health:** sensors are used to predict when a tool or a motor will fail.

Each side misses something. A rock model does not know that the tool is worn. A maintenance model does not know that the next layer is hard. The dangerous case is often the combination: a worn tool, under high torque, entering hard rock.

A second problem is trust. A single risk number does not help an operator who cannot see where it came from or what to change.

## Our Solution

LithoRisk trains one model for the rock and one for the machine. It joins them with a small, readable formula instead of a third black box.

| | Rock model alone | Maintenance model alone | LithoRisk |
|---|---|---|---|
| Uses well logs | Yes | No | Yes |
| Uses machine sensors | No | Yes | Yes |
| Scores hard rock and high load together | No | No | Yes, as a separate term |
| Shows how the score was built | No | No | Yes, every part is shown |
| Suggests what to change | No | No | Yes, each action is scored again by the model |

The table compares the approaches in general. It is not a benchmark against a specific product.

## Key Features

1. **Rock type prediction.** Nine rock types from 10 well log curves, extended to 64 features.
2. **Four models compared.** XGBoost, Random Forest, LightGBM and an LSTM, with the same split seed and the same metrics.
3. **Machine failure prediction.** An XGBoost model with calibrated probabilities, so its output can be used as a real probability in the score.
4. **Explainable risk fusion.** Geology, machine and interaction terms with all weights in one file, `component3_fusion/config.json`.
5. **Operating advisor.** Lists actions such as "reduce torque to p50" and shows the risk after each one, calculated with the real model.
6. **Interactive risk explorer.** Change torque, speed, wear or rock in the terminal and see the new score.
7. **Web calculator.** Sliders, presets and four ready scenarios. It runs fully in the browser and works on a phone.
8. **One command for each pipeline stage.** `app.py` checks the inputs, runs the stage and passes its output to the next one.

## How It Works

1. **Read the well logs.** Each LAS file is read in depth order. Rows with a missing curve are dropped, not guessed.
2. **Build features.** Sonic velocity, acoustic impedance and curve ratios are calculated. Each one also gets a rolling mean, a rolling deviation and a gradient.
3. **Predict the rock.** The model gives a probability for each of the nine rock types.
4. **Turn rock into hardness.** The probabilities are combined with a hardness table to get one expected hardness value.
5. **Predict machine failure.** Temperature, speed, torque, wear and machine type give a calibrated failure probability.
6. **Combine.** The formula joins geology, machine and their interaction into one score and a level.
7. **Advise.** Possible actions are applied one at a time, scored again and ranked by the risk that remains.

## System Architecture

```text
 Well logs (LAS)                          Machine sensors (CSV)
 GR RHOB NPHI PEF DTC ...                 temperature, rpm, torque, wear
        |                                          |
        v                                          v
 component1_geology                        component2_machine
 64 features -> XGBoost                    11 features + type -> XGBoost
 9 rock probabilities                      calibrated failure probability
        |                                          |
        v                                          |
 hardness table                                    |
 expected hardness                                 |
        |                                          |
        +--------------------+---------------------+
                             v
                    component3_fusion
          0.30 geology + 0.40 machine + 0.30 interaction
                             |
                             v
              score 0 to 1  ->  LOW / MODERATE / HIGH / CRITICAL
                             |
            +----------------+-----------------+
            v                v                 v
     risk_engine.py    controller.py        web/
     explorer (JSON)   ranked actions       browser calculator
```

Random Forest, LightGBM and LSTM are comparison models for the rock step. The risk score uses XGBoost.

## Technology Stack

| Part | Tools |
|---|---|
| Language | Python 3 |
| Rock models | XGBoost, scikit-learn (Random Forest), LightGBM, PyTorch (LSTM) |
| Machine model | XGBoost with Platt calibration |
| Data handling | NumPy, pandas, SciPy, joblib |
| Charts | Matplotlib, seaborn |
| Terminal app | Python standard library |
| Web calculator | HTML, CSS and JavaScript, no framework and no server |
| Hosting | Vercel (static site) |

## Datasets

| Dataset | Used for | Size | Licence |
|---|---|---|---|
| [FORCE 2020 well log and lithofacies dataset](https://zenodo.org/records/4351156) | Rock type | 118 wells, 147,290 usable samples | CC BY 4.0 on Zenodo, original logs under NOLD 2.0 |
| [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) | Machine failure | 10,000 rows, synthetic | CC BY 4.0 |

Credit: P. Bormann, P. Aursand, F. Dilib, S. Manral and P. Dischington, *FORCE 2020 Well well log and lithofacies dataset for machine learning competition*, DOI 10.5281/zenodo.4351156. S. Matzka, *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine Learning Repository, DOI 10.24432/C5HS5C.

Some older notes in this repository call the well data "VOLVE". The files carry the FORCE 2020 labels and match that dataset's 118 wells.

The raw well logs (590 MB) are not in this repository. The machine data and the trained XGBoost models are included, so the risk tools work straight after installation.

## How the Risk Score Is Calculated

All inputs are scaled to 0 to 1 first.

```text
Risk        = 0.30 x Geology + 0.40 x Machine + 0.30 x Interaction

Geology     = expected hardness, scaled between chalk (17.6) and dolomite (45.7)
Machine     = 0.60 x failure probability + 0.40 x load
Load        = 0.30 x torque + 0.30 x speed + 0.25 x wear + 0.15 x temperature difference
Interaction = hardness x (0.50 x torque + 0.30 x wear + 0.20 x failure probability)
```

| Level | Score |
|---|---|
| LOW | below 0.30 |
| MODERATE | 0.30 to below 0.60 |
| HIGH | 0.60 to below 0.80 |
| CRITICAL | 0.80 and above |

The weights and limits were chosen by the team. They were not learned from accident data. Hardness comes from a table of typical values for each rock group, not from measurements in the wells.

## Results

### Rock type, nine classes

| Model | Accuracy | Macro F1 | Balanced accuracy | Log loss | Macro ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | **0.933** | 0.813 | 0.760 | 0.224 | **0.994** |
| LightGBM | 0.926 | 0.824 | **0.794** | **0.214** | **0.994** |
| XGBoost (used in the score) | 0.913 | **0.825** | 0.790 | 0.247 | 0.992 |
| LSTM | 0.902 | 0.725 | 0.715 | 0.268 | 0.989 |

The tree models were tested on 29,458 samples and the LSTM on 29,352 windows of 20 samples.

![ROC curves of the four rock models](model_evaluation/roc_macro_all_models.png)

### Machine failure, 1,500 test rows with 51 failures

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier score |
|---|---|---|---|---|---|---|
| 0.993 | 0.917 | 0.863 | 0.889 | 0.997 | 0.953 | 0.0057 |

It found 44 of the 51 failures and raised 4 false alarms.

### Does the combination matter?

The pipeline scores four test scenarios built from the data:

| | Normal machine | High load |
|---|---|---|
| **Softer rock** | 0.409 MODERATE | 0.537 MODERATE |
| **Harder rock** | 0.475 MODERATE | 0.615 HIGH |

Only the combination of harder rock and high load reaches HIGH. The web calculator uses more extreme presets (chalk against hard carbonates, and a failing machine), so its four scenarios spread wider: 0.066, 0.339, 0.444 and 0.848.

### How to read these numbers

- **The rock accuracy is optimistic.** Samples were split at random, so neighbouring depths of the same well appear in both training and test data. On a completely new well, expect lower accuracy. This has not been measured yet.
- **Accuracy alone hides the rare rocks.** Most samples are shale. Dolomite has only 25 test samples, its best F1 is 0.46, and the LSTM never predicts it. That is why macro F1 is shown.
- **For machine failure, look at recall and PR-AUC.** Only 3.4% of the test rows are failures, so a model that always says "no failure" would already reach 96.6% accuracy.
- **The machine data is synthetic,** so its results do not prove performance on a real rig.
- **Small differences are normal.** Running the saved rock model again gave 0.912, and retraining the machine model on another computer gave a PR-AUC of 0.951.

## Project Structure

```text
LithoRisk/
├── app.py                        Terminal app: menu, pipeline stages, explorer, advisor
├── risk_engine.py                Scores one situation (JSON in, JSON out)
├── controller.py                 Ranks actions that lower the risk
├── requirements.txt              Python packages
├── component1_geology/           Well logs to features, XGBoost rock model, hardness table
├── component1_geology_lightgbm/  LightGBM rock model and its metrics
├── random_forest_lithology/      Random Forest rock model and model comparison
├── lstm_model/                   LSTM rock model
├── component2_machine/           Machine data, failure model, calibration, evaluation
├── component3_fusion/            Risk formula, config.json, scenarios, figures
├── model_evaluation/             Metrics, confusion matrices and ROC curves of all models
├── web/                          Browser calculator (this is the live demo)
└── docs/                         Screenshot
```

## Getting Started

### Prerequisites

- Python 3.13 or newer
- Git
- Free disk space for the Python packages (the repository itself is about 35 MB)

### 1. Clone the repository

```bash
git clone https://github.com/sudharshan1812/LithoRisk.git
cd LithoRisk
```

### 2. Create an environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the packages

```bash
pip install -r requirements.txt
```

The LSTM also needs PyTorch. Install it only if you want to run stages 6 and 7:

```bash
pip install torch
```

### 4. Start the app

```bash
python app.py
```

### 5. Open the web calculator on your computer

```bash
python -m http.server 8000 --directory web
```

Then open http://localhost:8000.

### Deploying the web calculator

The `web/` folder is a plain static site. In Vercel, import the repository, set the root directory to `web`, choose the framework preset "Other" and deploy. It needs no environment variables.

## Command-Line Usage

| Command | What it does |
|---|---|
| `python app.py` | Opens the menu |
| `python app.py --ui` | Opens the interactive risk explorer |
| `python app.py --control` | Opens the operating advisor |
| `python app.py --status` | Shows which pipeline files exist |
| `python app.py --stage 5` | Runs one stage (1 to 7) |
| `python app.py --full` | Runs all stages. Needs the raw data and PyTorch |
| `python app.py --no-color` | Turns colours off |
| `python risk_engine.py --ranges` | Prints the allowed range of every input |
| `python risk_engine.py --compute` | Scores one situation, read as JSON |
| `python controller.py --suggest` | Ranks actions for one situation, read as JSON |

On a fresh copy, `--status` lists some large files as missing. That is expected, and stages 3, 4 and 5 still run.

### Score one situation

```bash
echo '{"type":"L","air_temp":300,"process_temp":311.5,"rpm":2000,"torque":68,"tool_wear":200,"lithology":{"Limestone":0.5,"Dolomite":0.5}}' | python risk_engine.py --compute
```

The most important lines of the answer:

```json
{
 "failure_probability": 0.901379,
 "expected_hardness": 44.05,
 "r_geo": 0.9399,
 "r_mach": 0.8358,
 "r_inter": 0.8068,
 "final_risk": 0.8584,
 "risk_level": "CRITICAL"
}
```

### Ask what to do

```bash
echo '{"lithology":{"Limestone":0.5,"Dolomite":0.5},"telemetry":{"type":"L","air_temp":300,"process_temp":311.5,"rpm":2000,"torque":68,"tool_wear":200}}' | python controller.py --suggest
```

Input units: temperatures in kelvin, torque in Nm, speed in rpm, wear in minutes. `type` is the product quality class of the AI4I data: `L`, `M` or `H`.

## Retraining the Models

The machine model needs no download:

```bash
python app.py --stage 3
python app.py --stage 4
python app.py --stage 5
```

These three stages took about 30 seconds in total on a laptop.

For the rock models:

1. Download the LAS files from [Zenodo](https://zenodo.org/records/4351156) and place the `.las` files directly in `component1_geology/`.
2. Create the training files with `python component1_geology/convert_split.py`.
3. Run `python app.py --stage 1`, then `python app.py --stage 2`.
4. For the LSTM, run `python lstm_model/convert_sequences.py`, then stages 6 and 7.
5. For Random Forest, open `random_forest_lithology/` and run `python random_forest_lithology.py`.

The generated files are large (more than 1 GB in total), so `.gitignore` keeps them out of the repository. The Random Forest file alone is 252 MB, above GitHub's limit of 100 MB per file.

## Example Use Case

A drilling engineer sees that the next layer is probably limestone and dolomite. The tool has been used for 200 minutes and torque is at 68 Nm.

1. The engineer enters the values. LithoRisk answers **0.858, CRITICAL**, with a failure probability of 0.90.
2. The breakdown shows that geology, machine and interaction are all high, so the cause is the combination.
3. The advisor says to stop, or to cut the load now, and to inspect the tool and the cooling.
4. It also shows the effect of each option: medium torque and speed lower the risk to **0.508**, and a full power-down lowers it to **0.490**. Both are MODERATE.

The engineer can see that slowing down helps but does not make this rock low risk. The final decision always stays with the person.

## Checks

There is no automated test suite yet. These checks were run by hand on a clean copy with Python 3.13 on Windows:

- `pip install -r requirements.txt` finished without errors.
- `app.py --status`, `risk_engine.py --compute` and `controller.py --suggest` gave the results shown above.
- The risk explorer opened, and the operating advisor replayed two machine samples.
- Stages 3, 4 and 5 ran to the end.
- The saved machine model reproduced its recorded test metrics.
- The web calculator gave the expected level in all four scenarios and had no sideways scrolling on a phone-sized screen.

Stages 1, 2, 6 and 7 were not repeated in that check, because they need the raw well logs.

## Security and Data Privacy

- The web calculator runs in your browser. The values you enter are not sent anywhere.
- The project needs no account, no API key and no database.
- Both datasets are public and contain no personal data.
- Random Forest and LightGBM models are saved as `.pkl` files when you train them. Loading a `.pkl` file can run code, so only open files that you created yourself.

## Limitations and Future Enhancements

### Current limitations

- Training and test samples come from the same wells, so rock accuracy is optimistic.
- The rock data and the machine data come from different sources. They were paired artificially and were not recorded on the same rig.
- Weights and risk levels have not been checked against real incidents.
- Hardness is a typical value for each rock group. Most of this dataset is hard on that scale, so the geology term is often near its maximum.
- In the web calculator, failure probability is a slider. The trained model runs only in the Python tools.
- The advisor only gives advice. It never controls a machine.

### Ideas for later (not implemented)

- Split the data by well and report the accuracy on wells the model has never seen.
- Use rock and machine data recorded together on one rig.
- Set the weights with drilling experts or incident records.
- Run the trained failure model in the browser.
- Add automated tests and a GitHub Actions workflow.

## Contributing

1. Fork the repository and create a branch.
2. Make one focused change.
3. Run `python app.py --stage 5` and the two JSON examples above to check that nothing broke.
4. Open a pull request that explains what changed and why.

Please do not commit raw data, `.pkl` files or `.npz` training files.

## License

The code is released under the Apache License 2.0. See [LICENSE](LICENSE). The datasets keep their own licences, listed under [Datasets](#datasets).

---

**LithoRisk: know the rock, know the machine, know the risk.**
