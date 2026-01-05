# CTG Signal Analysis - Programming Assignment

**Course:** Introduction to Digital Systems
**Program:** MSc in Digital Health

## Overview

This project analyzes Cardiotocographic (CTG) recordings to classify fetal health status based on pH values using signal processing and machine learning techniques. The dataset is from the Czech Technical University (CTU) and University Hospital in Brno (UHB), available on PhysioNet.

## Assignment Questions Addressed

1. **Data Loading**: Read CTG recordings using the `wfdb` library
2. **Delivery Filtering**: Filter for vaginal deliveries only (exclude Cesarean sections)
3. **Noise Removal**: Remove signals with >10% zero values
4. **Zero Handling**: Remove zero values from remaining signals
5. **pH Classification**: Separate recordings into normal (7.20-7.35) and abnormal pH groups
6. **Feature Extraction**: Extract 4 mandatory features (mean, std, RMSSD, Shannon entropy)
7. **kNN Classification**: Evaluate classification accuracy with and without mean feature

## Dataset

The CTG database contains:
- Fetal Heart Rate (FHR) signals
- Uterine contraction signals
- Clinical metadata (pH, delivery type, Apgar scores, etc.)

**Dataset Location:** `ctu-uhb-ctgdb/1.0.0/`

Download from: [PhysioNet CTU-UHB Database](https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/)

## Requirements

- Python 3.8 or higher
- See `requirements.txt` for package dependencies

## Installation

1. Clone or download this repository

2. Install required packages:
```bash
pip install -r requirements.txt
```

Or using pip3:
```bash
pip3 install -r requirements.txt
```

3. Ensure the CTG database is in the correct location:
```
firstAssignmentNew/
├── ctg_analysis.py
├── requirements.txt
├── README.md
└── ctu-uhb-ctgdb/
    └── 1.0.0/
        ├── 1001.dat
        ├── 1001.hea
        └── ... (other records)
```

## Usage

Run the analysis script:

```bash
python ctg_analysis.py
```

Or with Python 3:

```bash
python3 ctg_analysis.py
```

### Expected Output

The script will:
1. Load and filter CTG records
2. Extract features from clean signals
3. Train and evaluate kNN classifiers
4. Display results in the terminal
5. Save detailed results to `ctg_analysis_results.txt`

### Runtime

- **Without optional features**: ~30 seconds to 2 minutes
- **With optional features**: 5-15 minutes (sample entropy is computationally intensive)

## Project Structure

```
firstAssignmentNew/
├── ctg_analysis.py              # Main analysis script
├── requirements.txt             # Python package dependencies
├── README.md                    # This file
├── report.md                    # Q&A format report
├── Project_Report.md            # Detailed methodology report
├── ctg_analysis_results.txt     # Generated results (after running)
└── ctu-uhb-ctgdb/              # CTG database directory
    └── 1.0.0/                  # Dataset files
```

## Features Extracted

### Mandatory Features (Question 6)
1. **Mean**: Average fetal heart rate
2. **Standard Deviation (STD)**: Overall variability
3. **RMSSD**: Root Mean Square of Successive Differences (short-term variability)
4. **Shannon Entropy**: Signal complexity measure

### Optional Features (Implemented but not used in Question 7)
- Sample Entropy
- Permutation Entropy
- Haar Wavelet features (std at each decomposition level)

## Results

### Data Processing Pipeline
- **Total records**: 552
- **Vaginal deliveries**: ~506 (after filtering Cesarean sections)
- **Clean signals**: ~151 (after removing noisy signals with >10% zeros)
- **Valid records for analysis**: ~151 (with pH labels and extractable features)

### Classification Performance
- **Best kNN accuracy**: ~70% (with 4 features)
- **Optimal k value**: Varies between k=5 and k=11
- **Key finding**: Removing the mean feature slightly improves or maintains accuracy, suggesting heart rate variability is more discriminative than baseline heart rate

## Key Insights

1. **Data Quality Challenge**: ~70% of data discarded due to signal noise/dropouts
2. **HRV Importance**: Heart Rate Variability features (STD, RMSSD) are more predictive than mean FHR
3. **Entropy Matters**: Shannon entropy captures signal complexity related to fetal health
4. **Real-World Impact**: Automated CTG analysis requires rigorous quality control

## Code Structure

The script is organized by assignment questions:

```python
# Question 1: Data Loading
load_record_metadata()
load_ctg_signal()
get_all_records()

# Question 2: Filter Deliveries
filter_vaginal_deliveries()

# Question 3: Noise Removal
filter_clean_signals()

# Question 4: Zero Handling
remove_zeros()
interpolate_zeros()  # Optional method

# Question 5: pH Classification
classify_ph()
create_labeled_dataset()

# Question 6: Feature Extraction
extract_features()
calculate_rmssd()
calculate_shannon_entropy()

# Question 7: kNN Classification
evaluate_knn_classifier()
compare_multiple_classifiers()  # Optional
```

## Troubleshooting

### Common Issues

**Issue**: `ModuleNotFoundError: No module named 'wfdb'`
**Solution**: Install requirements: `pip install -r requirements.txt`

**Issue**: `Error: Data directory 'ctu-uhb-ctgdb/1.0.0' not found!`
**Solution**: Download the CTG database from PhysioNet and place it in the correct directory

**Issue**: Script runs very slowly
**Solution**: The script uses only mandatory features now (fast). If modified to use optional features, sample entropy calculation is O(N²) and can take 10-15 minutes.

**Issue**: Low classification accuracy
**Solution**: This is expected due to the small dataset size after quality filtering. ~70% accuracy is reasonable for this challenging task.

## Deliverables

1. ✅ **Code**: `ctg_analysis.py` - Complete implementation addressing all 7 questions
2. ✅ **Report**: `Project_Report.md` - Methodology and conclusions (2-3 pages)
3. ✅ **Q&A Report**: `report.md` - Structured answers to each question

## References

- PhysioNet CTU-UHB CTG Database: https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/
- WFDB Python Package: https://github.com/MIT-LCP/wfdb-python
- Assignment: "Programming Assignment: Processing Cardiotocographic Recordings"

## Author

Created for MSc Digital Health course assignment
Course: Introduction to Digital Systems

## License

This is an academic assignment. The CTG database has its own licensing terms on PhysioNet.
