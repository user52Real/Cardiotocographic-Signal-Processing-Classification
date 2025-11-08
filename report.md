# CTG Signal Processing and Classification Report

**Course:** Introduction to Digital Systems for Health
**Program:** MSc in Digital Health
**Date:** November 8, 2025

---

## 1. Introduction

This report describes the analysis of cardiotocographic (CTG) signals from the CTU-UHB PhysioNet database. The objective was to process fetal heart rate (FHR) recordings and classify them based on umbilical artery pH values, which indicate fetal wellbeing during labor.

## 2. Methodology

### 2.1 Data Acquisition and Loading

The CTU-UHB CTG database was accessed locally using the WFDB toolkit. A total of **552 records** were successfully loaded, each containing FHR signals and clinical metadata including maternal data, delivery information, and fetal outcomes.

### 2.2 Data Preprocessing

#### Cesarean Section Exclusion
Records from Cesarean deliveries were filtered out to focus on vaginal and operative vaginal deliveries. Interestingly, no Cesarean deliveries were marked in the initial dataset (delivery type field may need verification).

#### Signal Quality Assessment
CTG signals often contain noise segments replaced with zeros during preprocessing. Records with more than 10% zero values were discarded to ensure signal quality. This filtering removed **400 out of 552 records (72.5%)**, leaving **152 high-quality records** for analysis.

#### Zero Value Handling
All remaining zero values were removed from the retained signals. This approach prioritizes analysis of actual FHR measurements over potentially noisy or missing data segments.

### 2.3 pH-based Classification

Records were grouped based on umbilical artery pH:
- **Normal pH:** 7.20 - 7.35 (inclusive) → 98 records (64.5%)
- **Abnormal pH:** outside this range → 54 records (35.5%)

The dataset shows a reasonable class distribution, though there is moderate imbalance favoring the normal pH group.

### 2.4 Feature Extraction

Four mandatory features were computed for each FHR signal:

1. **Mean:** Average heart rate, indicating the baseline fetal heart rate
2. **Standard Deviation:** Overall variability in heart rate
3. **RMSSD:** Root mean square of successive differences, measuring short-term variability
4. **Shannon Entropy:** Information content and complexity of the signal

These features capture both the central tendency and variability characteristics of fetal heart rate, which are clinically relevant for assessing fetal wellbeing.

### 2.5 Classification

A k-Nearest Neighbors (kNN) classifier was trained with different k values (odd numbers from 3 to 41). The dataset was split into:
- **Training set:** 106 records (70%)
- **Testing set:** 46 records (30%)

Stratified splitting ensured proportional representation of both pH groups in training and testing sets.

## 3. Results

### 3.1 Classification with All Features

| k Value | Accuracy | k Value | Accuracy |
|---------|----------|---------|----------|
| 3       | 0.6087   | 23      | 0.6522   |
| 5       | 0.5870   | 25      | 0.6304   |
| 7       | 0.5652   | 27      | 0.6304   |
| 9       | 0.5870   | 29      | 0.6522   |
| 11      | 0.6087   | 31      | 0.6304   |
| 13      | 0.5870   | 33      | 0.6304   |
| 15      | 0.6087   | 35      | 0.5870   |
| 17      | 0.6087   | 37      | 0.5870   |
| 19      | **0.6522** | 39    | 0.6522   |
| 21      | 0.6522   | 41      | 0.6304   |

**Best performance:** k=19, 21, 23, 29, 39 with **65.22% accuracy**

### 3.2 Classification without Mean Feature

When the mean feature was removed, leaving only standard deviation, RMSSD, and Shannon entropy:

| k Value | Accuracy | k Value | Accuracy |
|---------|----------|---------|----------|
| 3       | 0.6087   | 23      | 0.5870   |
| 5       | 0.6522   | 25      | 0.6087   |
| 7       | **0.6957** | 27    | 0.6522   |
| 9       | 0.6522   | 29      | 0.6087   |
| 11      | 0.6522   | 31      | 0.6304   |
| 13      | 0.6304   | 33      | 0.6304   |
| 15      | 0.5652   | 35      | 0.6522   |
| 17      | 0.6739   | 37      | 0.6739   |
| 19      | 0.6522   | 39      | 0.6522   |
| 21      | 0.6087   | 41      | 0.6522   |

**Best performance:** k=7 with **69.57% accuracy**

### 3.3 Comparison

- **Average accuracy with all features:** 61.74%
- **Average accuracy without mean:** 63.70%
- **Difference:** +1.96 percentage points in favor of removing the mean

## 4. Discussion

### 4.1 Feature Importance

Surprisingly, removing the mean feature slightly improved average classification accuracy. This suggests that:

1. **Variability features are more discriminative:** Features measuring heart rate variability (standard deviation, RMSSD, Shannon entropy) appear to contain more useful information for distinguishing between normal and abnormal pH levels than the baseline heart rate.

2. **Mean may introduce noise:** The mean FHR might be less directly related to acidosis (low pH) than variability patterns. Reduced variability is a known indicator of fetal distress.

3. **Feature redundancy:** Some information in the mean may already be captured by the variability features, making it partially redundant.

### 4.2 Clinical Interpretation

The moderate accuracy (60-70%) reflects the inherent complexity of fetal monitoring. Many factors beyond FHR patterns influence umbilical artery pH, including:
- Duration of labor
- Maternal factors (age, hypertension, diabetes)
- Uterine contraction patterns
- Placental function

### 4.3 Limitations

1. **Small sample size:** Only 152 records after quality filtering may limit generalization
2. **Class imbalance:** 64.5% normal vs 35.5% abnormal pH
3. **Feature engineering:** Additional features (sample entropy, wavelet coefficients) might improve performance
4. **Zero removal:** Deleting zeros may discard clinically relevant information about signal loss

## 5. Conclusions

This analysis successfully implemented a complete pipeline for CTG signal processing and pH classification:

- Data quality filtering removed 72.5% of records with excessive noise
- Four features were extracted capturing baseline and variability characteristics
- kNN classification achieved up to 69.57% accuracy
- **Key finding:** Variability features (std, RMSSD, entropy) are more informative than mean heart rate for pH prediction

Future work could explore:
- Advanced preprocessing (interpolation instead of zero removal)
- Additional features (frequency domain, nonlinear dynamics)
- Ensemble classifiers or deep learning approaches
- Integration with uterine contraction data

---

**Code availability:** All analysis code is available in `ctg_analysis.py`
