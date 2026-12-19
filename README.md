# EcoGrid – Power Plant Emission Risk Classifier

## Overview

EcoGrid is a machine-learning application that classifies power plants into Low, Medium, and High emission-risk categories using operational and plant characteristics from the U.S. EPA's eGRID2023 dataset.

The project also includes rule-based retirement screening, exploratory anomaly detection, model comparison, and a Streamlit dashboard.

## Data source and setup

EcoGrid uses the **U.S. EPA eGRID2023 Revision 2** Excel workbook. The workbook is a public dataset and is intentionally not committed to this repository because it is a large binary file.

1. Download **eGRID2023 Data (Revision 2)** from the [U.S. EPA Detailed Data page](https://www.epa.gov/egrid/detailed-data).
2. Save the downloaded workbook in the repository root with this exact filename:

   `egrid2023_data_rev2.xlsx`

3. Confirm that the workbook contains the plant-level worksheet named `PLNT23`.

The project uses the 2023 data year; it should not be described as real-time or current-year plant data. Use the Revision 2 workbook so the results match the version used by this project.

## Installation

```bash
git clone https://github.com/KrishnaPriya030/ecogrid.git
cd ecogrid
python -m venv .venv
```

Activate the virtual environment:

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the complete pipeline

Run this command from the repository root after placing the workbook there:

```bash
python run_pipeline.py --data egrid2023_data_rev2.xlsx
```

This command loads and cleans the plant data, creates the emission-risk labels, performs the additional analyses, trains and evaluates the four classifiers, and saves the generated model artefacts under `models/`.

## Launch the dashboard

After the pipeline completes successfully:

```bash
streamlit run app.py
```

The dashboard uses the generated files in `models/`. Keep the original workbook available when using dashboard sections that recreate the held-out test predictions.

## Reproducibility notes

- The source workbook is excluded from Git by the `.gitignore` rule for `*.xlsx`; each user must download it from the EPA source.
- Use the same eGRID2023 Revision 2 workbook and the commands above when reproducing the reported results.
- Model metrics can vary if the dataset revision, preprocessing, feature definitions, random seed, or dependency versions are changed.
- The risk categories are relative categories derived from the project's percentile-based emissions score. They are not regulatory compliance grades or direct measures of emissions per MWh.
- Retirement screening is a rule-based flag, not a supervised retirement prediction model.
- Anomaly detection is an exploratory analysis and is separate from the supervised risk classifier.

## Technologies

- Python, Pandas, NumPy
- Scikit-learn, SciPy
- Streamlit, Plotly, Matplotlib
- Joblib, OpenPyXL

## Author

Krishna Priya
