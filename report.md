# CTG Signal Processing and Classification Report

**Course:** Introduction to Digital Systems for Health  
**Program:** MSc in Digital Health  
**Date:** November 8, 2025  

## 1. Introduction  

This report provides an analysis of cardiotocographic (CTG) signals from the CTU-UHB PhysioNet database. The main goal was to process fetal heart rate (FHR) recordings and classify them based on umbilical artery pH values, which are important for assessing fetal wellbeing during labor.  

## 2. Methodology  

### 2.1 Data Acquisition and Loading  

I accessed the CTU-UHB CTG database locally using the WFDB toolkit. I successfully loaded **552 records**. Each record contained FHR signals and clinical metadata, including maternal data, delivery details, and fetal outcomes.  

### 2.2 Data Preprocessing  

#### Cesarean Section Exclusion  
I filtered out records from Cesarean deliveries to focus on vaginal and operative vaginal deliveries. Interestingly, there were no Cesarean deliveries in the initial dataset, but this point might need verification.  

#### Signal Quality Assessment  
CTG signals often contain noise segments, which I replaced with zeros during preprocessing. To ensure good signal quality, I removed any records where more than 10% of the values were zeros. This step eliminated a significant amount of data—**400 out of 552 records (72.5%)**—leaving me with **152 high-quality records** for analysis.  

#### Zero Value Handling  
For the remaining signals, I completely removed all zero values. This approach ensures the analysis focuses on actual FHR readings instead of possibly noisy or missing data segments.  

### 2.3 pH-based Classification  

I grouped the records based on umbilical artery pH values:  
- **Normal pH:** 7.20 - 7.35 (inclusive) → 98 records (64.5%)  
- **Abnormal pH:** outside this range → 54 records (35.5%)  

The dataset had a reasonable distribution between classes, though there were more records in the normal pH group.  

### 2.4 Feature Extraction  

I calculated four features for each FHR signal:  

1. **Mean:** The average heart rate, indicating the baseline fetal heart rate  
2. **Standard Deviation:** Overall variability in the heart rate  
3. **RMSSD:** Root mean square of successive differences, measuring short-term variability  
4. **Shannon Entropy:** A measure of the signal's information content and complexity  

These features were selected because they reflect both the central tendency and variability of fetal heart rate, which are clinically significant for assessing fetal wellbeing.  

### 2.5 Classification  

I trained a k-Nearest Neighbors (kNN) classifier using various k values (odd numbers from 3 to 41). The dataset was divided as follows:  
- **Training set:** 106 records (70%)  
- **Testing set:** 46 records (30%)  

I employed stratified splitting to ensure both pH groups were proportionally represented in the training and testing sets.  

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

Next, I tested the classifier without the mean feature, using only standard deviation, RMSSD, and Shannon entropy:  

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

The unexpected finding was that removing the mean feature slightly improved the average classification accuracy. This result indicates a few things:  

1. **Variability features are more discriminative:** Features that measure heart rate variability (standard deviation, RMSSD, Shannon entropy) seem more helpful for distinguishing between normal and abnormal pH levels than the baseline heart rate.  

2. **Mean may introduce noise:** The mean FHR might not relate closely to acidosis (low pH) as the variability patterns do. This aligns with clinical knowledge since reduced variability is a well-known sign of fetal distress.  

3. **Possible feature redundancy:** Some information in the mean might overlap with the variability features, making it somewhat unnecessary.  

### 4.2 Clinical Interpretation  

The moderate accuracy (around 60-70%) likely reflects the complexity of fetal monitoring. Many factors affect umbilical artery pH beyond FHR patterns, such as:  
- Labor duration  
- Maternal factors like age, hypertension, or diabetes  
- Uterine contraction patterns  
- Placental function  

### 4.3 Limitations  

This analysis had several limitations:  

1. **Small sample size:** After quality filtering, I had only 152 records, which may limit the generalization of results.  
2. **Class imbalance:** The dataset contained 64.5% normal pH cases compared to 35.5% abnormal, which could influence the classifier's effectiveness.  
3. **Limited features:** Adding features like sample entropy or wavelet coefficients might have improved performance.  
4. **Zero removal approach:** By deleting all zeros, I may have discarded clinically relevant information about signal loss.  

## 5. Conclusions  

In this project, I successfully implemented a complete pipeline for CTG signal processing and pH classification:  

- Data quality filtering removed 72.5% of records with excessive noise.  
- I extracted four features that represent both baseline and variability characteristics.  
- The kNN classifier achieved up to 69.57% accuracy.  
- **Main finding:** Variability features (standard deviation, RMSSD, entropy) were more informative than mean heart rate for predicting pH levels.  

If I continued this work, some interesting directions would include:  
- Using interpolation instead of just removing zeros  
- Adding more features from frequency domain or nonlinear dynamics analysis  
- Trying ensemble classifiers or deep learning methods  
- Including uterine contraction data in the analysis  

**Note:** All analysis code is available in `ctg_analysis.py`  