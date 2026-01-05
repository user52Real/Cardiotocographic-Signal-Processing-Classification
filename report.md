# Programming Assignment: Processing Cardiotocographic Recordings
**Course:** Introduction to Digital Systems  
**Program:** MSc in Digital Health

---

## 1. Introduction

The objective of this assignment was to develop a computational pipeline to process Cardiotocographic (CTG) recordings and evaluate whether fetal health status—specifically indicated by pH values—could be predicted using signal processing and machine learning techniques. The dataset provided by the Czech Technical University (CTU) and the University Hospital in Brno (UHB) contains real-world physiological data, which presents unique challenges such as noise and variability.

This report outlines the methodology I followed to clean, process, and analyze this data, and discusses the conclusions reached from the classification experiments.

---

## 2. Methodology

My approach was divided into four main stages: Data Loading, Preprocessing, Feature Extraction, and Classification. I implemented the solution using Python, leveraging the `wfdb` library for signal reading and `scikit-learn` for the machine learning components.

### 2.1 Data Loading and Initial Filtering
The first step involved exploring the dataset structure. The database consists of 552 records, each containing a signal file (`.dat`) and a header file (`.hea`).
*   **Reading the Data:** I wrote a script to parse the header files to extract critical metadata, including the delivery type and the pH value measured from the umbilical artery blood sample.
*   **Filtering by Delivery Type:** As per the assignment requirements, I focused solely on **vaginal deliveries** (indicated by `Delivery type: 1`). I filtered out all Cesarean sections because the physiological stress and signal patterns might differ significantly, potentially confounding the analysis. This step reduced the dataset from 552 to 506 records.

### 2.2 Signal Preprocessing and Noise Removal
One of the most significant challenges I encountered was the quality of the raw signals. CTG signals are prone to artifacts and signal loss (dropouts).
*   **Noise Detection:** I implemented a quality control check that calculated the percentage of zero values in each Fetal Heart Rate (FHR) signal. Zero values in this context represent signal loss or invalid measurements.
*   **Thresholding:** I decided to discard any recording that had **more than 10% zero values**. This was a strict filter, but necessary to ensure that the features we extracted later were based on reliable data.
*   **Impact:** This step was drastic—it removed 355 records, leaving us with only **151 clean records**. This highlights a major reality in digital health: a large portion of collected data may be unusable for automated analysis without rigorous quality control.
*   **Zero Handling:** For the remaining 151 records, I removed the remaining zero values entirely to prevent them from skewing statistical calculations like the mean or entropy.

### 2.3 Feature Extraction
To translate the raw time-series signals into a format suitable for machine learning, I extracted features that capture different aspects of the heart rate dynamics. I focused on four key features:

1.  **Mean FHR:** The average heart rate over the recording. This gives a baseline of the fetal condition.
2.  **Standard Deviation (STD):** This measures the overall variability of the signal. A healthy fetus typically shows good variability.
3.  **RMSSD (Root Mean Square of Successive Differences):** This is a standard measure of short-term variability, reflecting the beat-to-beat changes. It is often linked to parasympathetic nervous system activity.
4.  **Shannon Entropy:** I calculated this to measure the complexity or "unpredictability" of the signal distribution.

I also explored implementing **Sample Entropy** and **Permutation Entropy** as optional features. However, during testing, I found these to be extremely computationally intensive for the full dataset. To keep the script efficient for this assignment, I focused my final analysis on the four robust features listed above.

### 2.4 Classification Strategy
The goal was to classify fetuses into two groups based on their pH:
*   **Normal:** pH between 7.20 and 7.35 (inclusive).
*   **Abnormal:** pH < 7.20 or > 7.35.

I used the **k-Nearest Neighbors (kNN)** classifier. I chose kNN because it is intuitive and non-parametric, making it a good baseline for this type of problem.
*   **Experimental Setup:** I split the clean dataset (151 records) into a training set (70%) and a testing set (30%). I used stratified sampling to ensure that the ratio of normal to abnormal cases was preserved in both sets.
*   **Normalization:** Since features like "Mean" (around 140 bpm) and "Entropy" (around 4-5) have vastly different scales, I applied `StandardScaler` to normalize all features to have a mean of 0 and a variance of 1. This is crucial for kNN, which relies on distance calculations.
*   **Parameter Tuning:** I ran the classifier with odd values of `k` ranging from 3 to 41 to find the optimal number of neighbors.

---

## 3. Results

### 3.1 Dataset Composition
After all preprocessing steps, the final dataset used for classification consisted of **151 records**:
*   **Normal pH:** 98 records (65%)
*   **Abnormal pH:** 53 records (35%)

This class imbalance is worth noting, as it means a classifier could achieve 65% accuracy simply by guessing "Normal" every time. Therefore, we were looking for accuracy significantly higher than this baseline.

### 3.2 Classification Performance
I performed two rounds of experiments: one using all four features, and one excluding the "Mean" feature.

**Experiment A: All Features (Mean, STD, RMSSD, Entropy)**
*   The accuracy fluctuated as `k` changed.
*   The best performance was achieved at **k=5**, with an accuracy of **69.6%**.
*   For larger values of `k`, the accuracy generally hovered around 60-65%.

**Experiment B: Without Mean (STD, RMSSD, Entropy)**
*   Surprisingly, removing the Mean feature did not hurt performance.
*   The best accuracy remained at **69.6%** (at k=11).
*   On average, across all values of `k`, the accuracy actually **improved by about 3%** when the Mean was removed.

### 3.3 Comparison with Other Classifiers
To contextualize the kNN results, I briefly tested other algorithms:
*   **Naive Bayes** performed similarly to kNN (~63%).
*   **Random Forest** and **Decision Trees** performed poorly (~55%), likely overfitting the small training set.

---

## 4. Discussion and Conclusions

### 4.1 The Role of Heart Rate Variability
One of the most interesting findings from this assignment was the behavior of the "Mean" feature. Intuitively, one might think the average heart rate is a strong indicator of health. However, my results showed that removing it slightly improved the model's stability.

This suggests that **Heart Rate Variability (HRV)**—captured by STD and RMSSD—and signal complexity (Entropy) are more discriminative for pH status than the baseline heart rate. This aligns with physiological theory, which states that a healthy fetus has a variable heart rate due to an active nervous system, while a stressed fetus might show reduced variability.

### 4.2 The Challenge of Real-World Data
The most significant takeaway for me was the sheer amount of data that had to be discarded. Losing 70% of the dataset to noise (dropouts > 10%) is a substantial loss. It highlights that in a clinical setting, ensuring good signal quality during acquisition is just as important as the analysis algorithms themselves. If we had tried to impute (interpolate) that much missing data, we likely would have introduced significant bias.

### 4.3 Limitations and Future Work
While achieving ~70% accuracy is a promising start (better than random guessing), it is not yet high enough for reliable clinical diagnosis.
*   **Sample Size:** The strict filtering left us with a very small dataset (151 records). A larger dataset would likely stabilize the training and allow for more complex models.
*   **Advanced Features:** With more computing power or optimized code, incorporating non-linear features like Sample Entropy or Wavelet analysis could potentially capture subtle patterns that standard statistics miss.

In conclusion, this project demonstrated that while automated classification of fetal health from CTG signals is possible, it relies heavily on rigorous data cleaning and the selection of features that capture the *dynamics* of the signal rather than just its baseline values.
