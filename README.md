# Neural Network Analysis of Fitbit Data

Data Science laboratory assignment: regression and activity classification with feedforward networks, a CNN and an LSTM.

## Setup

The project was run with Python 3.13.7 on CPU. From the project root, create a virtual environment and install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Open the notebooks in VS Code or another Jupyter-compatible editor and select the `.venv` Python interpreter as the kernel. Run them with `code/` as the working directory. CUDA is not required.

## Input data

Extract the supplied Fitbit dataset into the following directories, preserving the CSV filenames:

```text
data/
  mturkfitbit_export_3.12.16-4.11.16/
    Fitabase Data 3.12.16-4.11.16/
  mturkfitbit_export_4.12.16-5.12.16/
    Fitabase Data 4.12.16-5.12.16/
```

## Execution

1. Run `code/lab1.ipynb` from top to bottom. It merges and cleans the data, produces descriptive statistics and runs the four feedforward exercises.
2. Run `code/lab2.ipynb` from top to bottom. It reuses the cleaned tables for CNN activity classification and LSTM heart rate prediction.

Hyperparameters are defined next to each exercise. Restart the kernel and run all cells after changing a Python module to avoid using a previously imported version.

## Exercises

| Notebook | Exercise | Python module |
|---|---|---|
| `lab1.ipynb` | Next-night sleep duration regression | `t1_sleep.py` |
| `lab1.ipynb` | Daily step regression from previous consecutive days | `t1_activity.py` |
| `lab1.ipynb` | Three-class daily activity classification | `t2_activity.py` |
| `lab1.ipynb` | Four-class activity classification using activity and METs | `t2_activity.py` |
| `lab2.ipynb` | CNN classification with stratified cross validation | `t3_conv.py` |
| `lab2.ipynb` | Next-hour heart rate prediction from hourly sequences | `t4_lstm.py` |

`fitbit_preprocess_sol.py` prepares the data for Laboratory 2. Earlier notebooks are retained as reference; the execution entry points are `lab1.ipynb` and `lab2.ipynb`.

Feedforward exercises use training/validation/test splits of 70/15/15. Classification splits are stratified. The CNN reserves 20% for test, performs five-fold validation on the remainder and retrains on all development data. The LSTM splits each participant's hours chronologically before creating consecutive windows. Scaling is fitted on training data only, and the lowest-validation-loss weights are selected during training. LSTM test errors are reported in beats per minute.

## Generated files

```text
data/
  full_path/             # Merged tables
  full_path_clean/       # Processed tables
  classification_data.csv
  lstm_hourly.csv        # Cached hourly data for the LSTM
results/
  data/                  # Statistics report and exploratory plots
  t1_sleep/
  t1_activity/
  t2_activity/
  t2_multitable/
  t3_conv/
  t4_lstm/
```

Exercise folders contain metrics, predictions and plots. The CNN also saves cross-validation summaries and the LSTM saves its training history.

Existing merged CSVs are skipped. Cleaning and statistics are skipped when `results/data/table_statistics.txt` exists. To regenerate from changed source data, remove the affected generated merged and cleaned tables and the statistics report before rerunning Laboratory 1. Remove `data/lstm_hourly.csv` if the hourly source data changes. The first LSTM preparation can take longer because it aggregates the original heart rate recordings.

For overlapping daily activity records, April-May takes precedence over March-April for the same participant and date. Exact duplicate rows are removed. Each exercise prepares its own dataset rather than constructing one global table.

## Assignment material

- `datascience_lab1.pdf`: feedforward regression and classification tasks.
- `DS_Lab2.pdf`: CNN and LSTM tasks.

The written analysis, literature review, interpretation, study limitations, proposed study design and individual contributions are provided in the separate group report. Submit the report together with the notebooks, Python modules, dependency file and required input data in the requested archive.
