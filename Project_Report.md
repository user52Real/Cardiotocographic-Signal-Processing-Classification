# Programming Assignment: Processing Cardiotocographic Recordings
**Course:** Introduction to Digital Systems  
**Program:** MSc in Digital Health

---

## Question 1
**Find and download the files to your computer. Then make sure you can read them.**

**Answer:**
I started by downloading the dataset from the PhysioNet website (CTU-UHB database). To read these files in Python, I installed the `wfdb` library using pip. I then wrote a script to load the records, which consist of `.dat` files (containing the signals) and `.hea` files (containing the header information). I successfully loaded all 552 records and parsed their headers to extract important metadata like the pH value and delivery type.

---

## Question 2
**Identify whether the delivery was normal or via Cesarean section. Then, exclude the files that come from Cesarean deliveries.**

**Answer:**
I inspected the header files for the "Delivery type" field. According to the documentation, a value of `1` indicates a vaginal delivery. I wrote a filtering function that checked this field for every record.
*   **Total records scanned:** 552
*   **Vaginal deliveries found:** 506
*   **Cesarean sections excluded:** 46

I proceeded with the 506 records identified as vaginal deliveries.

---

## Question 3
**Identify and discard all signals where more than 10% of the values are zeros.**

**Answer:**
Real-world physiological signals often contain noise or signal loss. I calculated the percentage of zero values for each of the 506 vaginal delivery records. If a record had more than 10% zeros, I considered it too noisy to be reliable and discarded it.
*   **Records removed:** 355
*   **Clean records remaining:** 151

This step significantly reduced the dataset size, but it ensured that the subsequent analysis was performed on high-quality data.

---

## Question 4
**For the signals you choose to work with, handle the zero values.**

**Answer:**
For the 151 remaining "clean" records, there were still some zero values present (less than 10%). I chose the mandatory method suggested in the assignment: **removing the zero values entirely**. This means I filtered the signal arrays to keep only the non-zero samples before calculating any features. This prevents the zeros from artificially lowering the mean heart rate or affecting variability calculations.

---

## Question 5
**Separate the recordings into two groups: those with normal pH and those with abnormal pH.**

**Answer:**
I used the pH values extracted from the file headers to label each of the 151 clean records. Following the assignment guidelines:
*   **Normal pH (7.20 - 7.35):** I found **98 records** in this group.
*   **Abnormal pH (< 7.20 or > 7.35):** I found **53 records** in this group.

This created the labeled dataset I used for the classification task.

---

## Question 6
**Extract features from the signal.**

**Answer:**
To analyze the signals, I extracted a comprehensive set of features from the Fetal Heart Rate (FHR) data for each record:

**Mandatory Features:**
1.  **Mean:** The average heart rate.
2.  **Standard Deviation (STD):** A measure of the overall variability of the heart rate.
3.  **RMSSD:** The Root Mean Square of Successive Differences, which measures short-term (beat-to-beat) variability.
4.  **Shannon Entropy:** A measure of the signal's complexity or unpredictability.

**Optional Features:**
I also implemented and extracted advanced features to capture more complex signal dynamics:
5.  **Sample Entropy:** A robust measure of complexity that is less sensitive to data length.
6.  **Permutation Entropy:** A measure of the complexity of the time series based on the order of values.
7.  **Haar Wavelet Features:** I performed a wavelet decomposition (up to level 4) and calculated the standard deviation of the coefficients at each level to capture features at different time scales.

I calculated these features for all 151 records after removing the zeros.

---

## Question 7
**Use the k-Nearest Neighbors (kNN) classifier to compute the classification accuracy based on pH and the four mandatory features above. Report the accuracy for the odd numbers of neighbors in range [3...41]. Remove the feature “mean”. What do you observe?**

**Answer:**
I used the k-Nearest Neighbors (kNN) algorithm to classify the records as "Normal" or "Abnormal" based on the extracted features. I split the data into 70% training and 30% testing sets and standardized the features.

**Part 1: With the "Mean" feature**
I ran the classifier with odd `k` values from 3 to 41.
*   The accuracy fluctuated, but the best result was **69.6%** at **k=5**.
*   For many other values of k, the accuracy was around 60-65%.

**Part 2: Without the "Mean" feature**
I removed the "Mean" feature and repeated the experiment using only STD, RMSSD, and Entropy.
*   The best accuracy remained **69.6%** (at **k=11**).
*   **Observation:** Surprisingly, the average accuracy across all `k` values actually **improved slightly (by about 3%)** when I removed the Mean.

**Conclusion:**
This observation suggests that the absolute baseline heart rate (Mean) is less important for predicting pH status than the *variability* (STD, RMSSD) and *complexity* (Entropy) of the signal. In fact, the Mean might act as a confounding factor in some cases. This aligns with the physiological understanding that a healthy fetus is characterized by a variable heart rate, while a stressed fetus often shows reduced variability.

Overall, achieving ~70% accuracy is a promising start, but it highlights the difficulty of predicting fetal health from basic time-domain features alone, especially given the limited size of the clean dataset.
