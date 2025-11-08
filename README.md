# CTG Signal Analysis Project

This project analyzes cardiotocographic (CTG) signals from the CTU-UHB PhysioNet database for fetal monitoring and pH classification.

## Project Structure

```
ds4health-c2-course/
├── ctg_analysis.py          # Main analysis script
├── report.md                # Project report (2-3 pages)
├── README.md                # This file
├── ProgrammingProject.md    # Assignment requirements
├── prompt.md                # Project notes
├── ctu-uhb-ctgdb/          # Dataset directory
│   └── 1.0.0/              # PhysioNet CTU-UHB records
└── env/                     # Python virtual environment
```

## Requirements

- Python 3.9+
- Required packages (installed in virtual environment):
  - wfdb
  - numpy
  - scipy
  - scikit-learn
  - matplotlib

## Installation

The virtual environment is already set up with all dependencies. To activate it:

```bash
source env/bin/activate
```

If you need to reinstall packages:

```bash
pip install wfdb numpy scipy scikit-learn matplotlib
```

## Usage

Run the complete analysis:

```bash
python ctg_analysis.py
```

The script will:
1. Load the CTU-UHB dataset
2. Filter out Cesarean deliveries
3. Remove poor quality signals (>10% zeros)
4. Clean remaining signals
5. Group records by pH (normal: 7.20-7.35)
6. Extract features (mean, std, RMSSD, Shannon entropy)
7. Train kNN classifiers with different k values
8. Compare performance with and without mean feature

## Output

The script prints:
- Progress for each processing step
- Number of records at each filtering stage
- Classification accuracies for k=3 to k=41 (odd values)
- Comparison of results with and without mean feature
- Best k values and observations

## Assignment Questions Addressed

### Question 1: Data Access
- Loads records using WFDB toolkit
- Parses metadata from .hea files

### Question 2: Cesarean Exclusion
- Filters delivery type field
- Keeps only vaginal and operative vaginal deliveries

### Question 3: Signal Quality
- Calculates zero percentage in each signal
- Discards signals with >10% zeros

### Question 4: Zero Handling
- Removes all zero values from retained signals
- Ensures minimum signal length for analysis

### Question 5: pH Grouping
- Normal: pH 7.20-7.35 (inclusive)
- Abnormal: pH outside this range

### Question 6: Feature Extraction
- Mean (average FHR)
- Standard deviation (overall variability)
- RMSSD (short-term variability)
- Shannon entropy (signal complexity)

### Question 7: Classification
- kNN classifier with k=3 to k=41 (odd values)
- Comparison with and without mean feature
- Stratified train-test split (70%-30%)

## Results Summary

- **Dataset:** 552 records → 152 after quality filtering
- **pH groups:** 98 normal, 54 abnormal
- **Best accuracy with all features:** 65.22% (k=19, 21, 23, 29, 39)
- **Best accuracy without mean:** 69.57% (k=7)
- **Key finding:** Variability features are more discriminative than mean

## Author

MSc in Digital Health student
Course: Introduction to Digital Systems for Health

## Dataset Citation

Chudáček V, Spilka J, Burša M, Janků P, Hruban L, Huptych M, Lhotská L.
Open access intrapartum CTG database. BMC Pregnancy and Childbirth 2014 14:16.
https://physionet.org/content/ctu-uhb-ctgdb/
