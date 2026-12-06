# Neural Network Analysis of Fitbit Data

Data Science laboratory assignment using feedforward networks, a CNN and an LSTM to analyze Fitbit activity, sleep and heart rate data.

## Installation

Tested with Python 3.13.7. From the project root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Open the notebooks in a Jupyter-compatible editor and select the `.venv` Python interpreter as the kernel. All models run on CPU.

## Execution

Run the notebooks with `code/` as the working directory, in this order:

1. `lab1.ipynb`: data merging, cleaning, exploration, sleep and step regression, and activity classification.
2. `lab2.ipynb`: CNN activity classification and LSTM heart rate prediction.

Run all cells from top to bottom. Hyperparameters are defined within each exercise.

## Project Structure

```text
code/
  lab1.ipynb
  lab2.ipynb
  t1_sleep.py
  t1_activity.py
  t2_activity.py
  t3_conv.py
  t4_lstm.py
  fitbit_preprocess_sol.py
data/
  mturkfitbit_export_3.12.16-4.11.16/
    Fitabase Data 3.12.16-4.11.16/
  mturkfitbit_export_4.12.16-5.12.16/
    Fitabase Data 4.12.16-5.12.16/
requirements.txt
```

The original CSV files are stored in the two recording-period folders. The notebooks generate the processed data under `data/` and save statistics, metrics, predictions and plots under `results/`, grouped by exercise.

Existing merged files, the statistics report and the LSTM hourly cache are reused. To regenerate all data, remove `data/full_path/`, `data/full_path_clean/`, `data/lstm_hourly.csv` and `results/data/table_statistics.txt` before rerunning both notebooks. Keep the original recording-period folders.
