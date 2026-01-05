# Programming Assignment: Processing Cardiotocographic Recordings
**Course:** Introduction to Digital Systems  
**Program:** MSc in Digital Health

---

## 1. Methodology

### Data Loading and Preprocessing
The dataset from the Czech Technical University (CTU) and University Hospital in Brno (UHB) was analyzed. The `wfdb` library was used to read the signals and header files.

**Filtering Steps:**
1.  **Delivery Type:** Records were filtered to include only **vaginal deliveries** (Delivery type = 1), excluding Cesarean sections.
2.  **Noise Removal:** Signals with significant noise were identified by calculating the percentage of zero values. Records with **more than 10% zeros** were discarded to ensure data quality.
3.  **Zero Handling:** For the remaining signals, zero values were removed (mandatory method) before feature extraction.

### pH Classification
Recordings were classified based on pH values extracted from the metadata:
-   **Normal pH:** 7.20 to 7.35 (inclusive)
-   **Abnormal pH:** < 7.20 or > 7.35

### Feature Extraction
The following features were extracted from the Fetal Heart Rate (FHR) signals:
-   **Mean:** Average heart rate
-   **Standard Deviation (STD):** Variability of the heart rate
-   **RMSSD:** Root Mean Square of Successive Differences (short-term variability)
-   **Shannon Entropy:** Measure of signal complexity

*(Note: Optional features like Sample Entropy and Permutation Entropy were implemented but disabled for the final run to ensure efficient execution time.)*

### Classification
A **k-Nearest Neighbors (kNN)** classifier was used to predict pH class (Normal vs. Abnormal).
-   **Data Split:** 70% training, 30% testing (stratified).
-   **Scaling:** Features were standardized using `StandardScaler`.
-   **Evaluation:** Accuracy was measured for odd `k` values from 3 to 41.
-   **Comparison:** The analysis was performed twice: once with all features (including Mean) and once without the Mean feature.

---

## 2. Results

### Dataset Statistics
-   **Total Records Scanned:** 552
-   **Vaginal Deliveries:** 506
-   **Clean Signals (<10% zeros):** 151
-   **Final Dataset Size:** 151 records
    -   **Normal pH:** 98
    -   **Abnormal pH:** 53

### kNN Classification Performance

The classification accuracy was evaluated for different values of `k`.

**Best Performance:**
-   **With Mean:** Best k = 5, Accuracy = **69.57%**
-   **Without Mean:** Best k = 11, Accuracy = **69.57%**

**Accuracy Comparison (Selected k values):**

| k | With Mean | Without Mean | Difference |
|---|---|---|---|
| 3 | 60.87% | 63.04% | +2.17% |
| 5 | 69.57% | 63.04% | -6.52% |
| 7 | 63.04% | 65.22% | +2.17% |
| 11 | 65.22% | 69.57% | +4.35% |
| 21 | 60.87% | 63.04% | +2.17% |
| 41 | 63.04% | 65.22% | +2.17% |

**Average Accuracy Difference:** Removing the mean feature resulted in an average accuracy increase of **+3.15%**.

### Classifier Comparison (Optional)
We compared kNN with other common classifiers:
1.  **kNN (k=7):** 63.04%
2.  **Naive Bayes:** 63.04%
3.  **SVM (RBF):** 60.87%
4.  **Random Forest:** 56.52%
5.  **Decision Tree:** 54.35%

---

## 3. Conclusions

1.  **Data Quality:** A significant portion of the dataset (approx. 70%) contained excessive noise (>10% zeros) and had to be discarded. This highlights the challenge of working with real-world physiological signals.
2.  **Feature Importance:** Surprisingly, **removing the "Mean" feature slightly improved classification accuracy** on average. This suggests that the absolute baseline heart rate might be less predictive of pH status than variability measures (STD, RMSSD) and complexity measures (Entropy). The mean heart rate varies naturally between fetuses and might act as a confounding factor rather than a discriminator for pH.
3.  **Model Performance:** The kNN classifier achieved a maximum accuracy of roughly **70%**. While better than random guessing, this indicates that pH prediction from basic time-domain features alone is challenging.
4.  **Classifier Comparison:** Simple models like kNN and Naive Bayes performed comparable to or better than more complex models like Random Forest on this small dataset (151 records), likely due to the small sample size where complex models are prone to overfitting.

---

## Appendix: Script Output
```text
QUESTION 1: Loading CTG records...
            Found 552 total records

QUESTION 2: Filtering vaginal deliveries...
Question 2: Found 506 vaginal deliveries out of 552 total records

QUESTION 3: Removing noisy signals (>10% zeros)...
Question 3: Retained 151 clean signals out of 506 records
            (removed 355 records with >10.0% zeros)

QUESTION 5: Creating pH-labeled dataset...
Question 5: Created labeled dataset with 151 records
            Normal pH (7.2-7.35): 98 records
            Abnormal pH: 53 records

QUESTION 6: Extracting features...
            (Mandatory: mean, std, rmssd, shannon_entropy)
            (Optional features disabled for faster execution)
Question 6: Extracted 4 features from 151 records
            Feature names: mean, std, rmssd, shannon_entropy

QUESTION 7: kNN Classification Analysis...
Best k (with mean): 5 | Accuracy: 0.6957
Best k (without mean): 11 | Accuracy: 0.6957
Average accuracy difference: +0.0315
```
