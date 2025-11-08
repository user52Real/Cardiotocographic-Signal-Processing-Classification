"""
Cardiotocographic (CTG) Signal Processing and Classification
Course: Introduction to Digital Systems for Health
MSc in Digital Health

This script processes fetal heart rate (FHR) signals from the CTU-UHB CTG database
and performs classification based on umbilical artery pH values.
"""

import os
import numpy as np
import wfdb
from scipy import stats
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# Question 1: Access and read data
# ============================================================================

def load_dataset(data_path):
    """
    Load all records from the CTU-UHB CTG database.

    Parameters:
    -----------
    data_path : str
        Path to the directory containing the dataset

    Returns:
    --------
    list of dict : List of records with signals and metadata
    """
    print("Question 1: Loading dataset from PhysioNet...")

    records = []
    record_files = [f.replace('.hea', '') for f in os.listdir(data_path) if f.endswith('.hea')]
    record_files.sort()

    for record_name in record_files:
        try:
            # Read the signal data
            record_path = os.path.join(data_path, record_name)
            signal = wfdb.rdrecord(record_path)

            # Read the header file to extract metadata
            with open(f"{record_path}.hea", 'r') as f:
                header_lines = f.readlines()

            # Parse metadata from header
            metadata = parse_metadata(header_lines)

            # Store record information
            record_data = {
                'name': record_name,
                'signals': signal.p_signal,
                'sig_names': signal.sig_name,
                'fs': signal.fs,
                'metadata': metadata
            }
            records.append(record_data)

        except Exception as e:
            print(f"Error loading record {record_name}: {e}")
            continue

    print(f"Successfully loaded {len(records)} records")
    return records


def parse_metadata(header_lines):
    """
    Parse metadata from the header file.

    Parameters:
    -----------
    header_lines : list
        Lines from the .hea file

    Returns:
    --------
    dict : Metadata including pH, delivery type, etc.
    """
    metadata = {}

    for line in header_lines:
        line = line.strip()

        # Parse pH value
        if line.startswith('#pH'):
            try:
                metadata['pH'] = float(line.split()[1])
            except:
                metadata['pH'] = None

        # Parse delivery type (1=vaginal, 2=operative vaginal, 3=Cesarean)
        if line.startswith('#Deliv. type'):
            try:
                metadata['delivery_type'] = int(line.split()[2])
            except:
                metadata['delivery_type'] = None

        # Parse other useful metadata
        if line.startswith('#Weight(g)'):
            try:
                metadata['weight'] = int(line.split()[1])
            except:
                metadata['weight'] = None

        if line.startswith('#Sex'):
            try:
                metadata['sex'] = int(line.split()[1])
            except:
                metadata['sex'] = None

    return metadata


# ============================================================================
# Question 2: Exclude Cesarean deliveries
# ============================================================================

def filter_cesarean(records):
    """
    Exclude all records corresponding to Cesarean sections.
    Delivery type: 1 = vaginal, 2 = operative vaginal, 3 = Cesarean

    Parameters:
    -----------
    records : list
        List of all records

    Returns:
    --------
    list : Records excluding Cesarean deliveries
    """
    print("\nQuestion 2: Filtering out Cesarean deliveries...")

    non_cesarean = []
    cesarean_count = 0

    for record in records:
        delivery_type = record['metadata'].get('delivery_type')

        # Keep only vaginal (1) and operative vaginal (2) deliveries
        if delivery_type in [1, 2]:
            non_cesarean.append(record)
        else:
            cesarean_count += 1

    print(f"Excluded {cesarean_count} Cesarean deliveries")
    print(f"Remaining records: {len(non_cesarean)}")

    return non_cesarean


# ============================================================================
# Question 3: Discard heavily zeroed signals
# ============================================================================

def filter_heavily_zeroed_signals(records, threshold=0.10):
    """
    Discard signals where more than 10% of samples are zeros.

    Parameters:
    -----------
    records : list
        List of records
    threshold : float
        Maximum allowed proportion of zeros (default: 0.10 for 10%)

    Returns:
    --------
    list : Records with acceptable signal quality
    """
    print(f"\nQuestion 3: Discarding signals with >{threshold*100}% zeros...")

    clean_records = []
    discarded = 0

    for record in records:
        # Check FHR signal (usually the first signal)
        fhr_signal = record['signals'][:, 0]

        # Calculate percentage of zeros
        zero_percentage = np.sum(fhr_signal == 0) / len(fhr_signal)

        if zero_percentage <= threshold:
            clean_records.append(record)
        else:
            discarded += 1

    print(f"Discarded {discarded} records with excessive zeros")
    print(f"Remaining records: {len(clean_records)}")

    return clean_records


# ============================================================================
# Question 4: Handle zeros in retained signals
# ============================================================================

def remove_zeros_from_signals(records):
    """
    Remove all zero-valued samples from the retained signals.

    Parameters:
    -----------
    records : list
        List of records with acceptable zero percentage

    Returns:
    --------
    list : Records with zeros removed from signals
    """
    print("\nQuestion 4: Removing zeros from retained signals...")

    cleaned_records = []

    for record in records:
        # Extract FHR signal
        fhr_signal = record['signals'][:, 0]

        # Remove zeros
        fhr_no_zeros = fhr_signal[fhr_signal != 0]

        # Only keep records that still have sufficient data after zero removal
        if len(fhr_no_zeros) > 100:  # Minimum samples needed for meaningful analysis
            record['fhr_clean'] = fhr_no_zeros
            cleaned_records.append(record)

    print(f"Cleaned {len(cleaned_records)} records (removed zeros)")

    return cleaned_records


# ============================================================================
# Question 5: pH-based grouping
# ============================================================================

def group_by_ph(records):
    """
    Group records by pH values.
    Normal pH: 7.20 - 7.35 (inclusive)
    Abnormal pH: outside this range

    Parameters:
    -----------
    records : list
        List of records with clean signals

    Returns:
    --------
    tuple : (normal_records, abnormal_records)
    """
    print("\nQuestion 5: Grouping records by pH...")

    normal_records = []
    abnormal_records = []
    no_ph_count = 0

    for record in records:
        ph = record['metadata'].get('pH')

        if ph is None:
            no_ph_count += 1
            continue

        # Normal pH range: 7.20 to 7.35 (inclusive)
        if 7.20 <= ph <= 7.35:
            record['ph_group'] = 'normal'
            normal_records.append(record)
        else:
            record['ph_group'] = 'abnormal'
            abnormal_records.append(record)

    print(f"Normal pH (7.20-7.35): {len(normal_records)} records")
    print(f"Abnormal pH: {len(abnormal_records)} records")
    print(f"Records without pH data: {no_ph_count}")

    # Combine for further processing
    classified_records = normal_records + abnormal_records

    return classified_records


# ============================================================================
# Question 6: Feature extraction
# ============================================================================

def calculate_rmssd(signal):
    """
    Calculate Root Mean Square of Successive Differences (RMSSD).

    Parameters:
    -----------
    signal : array
        Input signal

    Returns:
    --------
    float : RMSSD value
    """
    successive_diffs = np.diff(signal)
    rmssd = np.sqrt(np.mean(successive_diffs ** 2))
    return rmssd


def calculate_shannon_entropy(signal):
    """
    Calculate Shannon entropy of the signal.

    Parameters:
    -----------
    signal : array
        Input signal

    Returns:
    --------
    float : Shannon entropy value
    """
    # Create histogram to estimate probability distribution
    counts, _ = np.histogram(signal, bins=50)

    # Remove zero counts
    counts = counts[counts > 0]

    # Calculate probabilities
    probabilities = counts / np.sum(counts)

    # Calculate Shannon entropy
    entropy = -np.sum(probabilities * np.log2(probabilities))

    return entropy


def extract_features(records):
    """
    Extract mandatory features from each signal:
    1. Mean
    2. Standard deviation
    3. RMSSD (Root Mean Square of Successive Differences)
    4. Shannon entropy

    Parameters:
    -----------
    records : list
        List of records with clean FHR signals

    Returns:
    --------
    tuple : (features, labels)
    """
    print("\nQuestion 6: Extracting features...")

    features = []
    labels = []

    for record in records:
        signal = record['fhr_clean']

        # Calculate mandatory features
        mean = np.mean(signal)
        std = np.std(signal)
        rmssd = calculate_rmssd(signal)
        entropy = calculate_shannon_entropy(signal)

        features.append([mean, std, rmssd, entropy])
        labels.append(1 if record['ph_group'] == 'normal' else 0)

    features = np.array(features)
    labels = np.array(labels)

    print(f"Extracted features from {len(features)} records")
    print(f"Feature shape: {features.shape}")
    print(f"Feature names: ['Mean', 'Std Dev', 'RMSSD', 'Shannon Entropy']")

    return features, labels


# ============================================================================
# Question 7: Classification with kNN
# ============================================================================

def train_knn_classifier(features, labels, k_values=None):
    """
    Train k-Nearest Neighbors classifier and report accuracy for different k values.

    Parameters:
    -----------
    features : array
        Feature matrix
    labels : array
        Class labels
    k_values : list
        List of k values to test (default: odd numbers from 3 to 41)

    Returns:
    --------
    dict : Dictionary with k values as keys and accuracies as values
    """
    print("\nQuestion 7: Training kNN classifier...")

    if k_values is None:
        k_values = list(range(3, 42, 2))  # Odd numbers from 3 to 41

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.3, random_state=42, stratify=labels
    )

    print(f"\nTraining set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")

    results = {}

    print("\nTesting different k values:")
    print("-" * 50)

    for k in k_values:
        # Train kNN classifier
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)

        # Predict on test set
        y_pred = knn.predict(X_test)

        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        results[k] = accuracy

        print(f"k = {k:2d}: Accuracy = {accuracy:.4f}")

    # Find best k
    best_k = max(results, key=results.get)
    print(f"\nBest k value: {best_k} with accuracy: {results[best_k]:.4f}")

    return results


def train_knn_without_mean(features, labels, k_values=None):
    """
    Train kNN classifier without the mean feature and compare results.

    Parameters:
    -----------
    features : array
        Feature matrix (with mean as first column)
    labels : array
        Class labels
    k_values : list
        List of k values to test

    Returns:
    --------
    dict : Dictionary with k values as keys and accuracies as values
    """
    print("\n" + "="*70)
    print("Training kNN WITHOUT mean feature...")
    print("="*70)

    # Remove mean feature (first column)
    features_no_mean = features[:, 1:]  # Keep only std, rmssd, entropy

    print(f"Feature shape without mean: {features_no_mean.shape}")
    print(f"Remaining features: ['Std Dev', 'RMSSD', 'Shannon Entropy']")

    if k_values is None:
        k_values = list(range(3, 42, 2))

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        features_no_mean, labels, test_size=0.3, random_state=42, stratify=labels
    )

    results = {}

    print("\nTesting different k values (without mean):")
    print("-" * 50)

    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        results[k] = accuracy

        print(f"k = {k:2d}: Accuracy = {accuracy:.4f}")

    best_k = max(results, key=results.get)
    print(f"\nBest k value: {best_k} with accuracy: {results[best_k]:.4f}")

    return results


def compare_results(results_with_mean, results_without_mean):
    """
    Compare classification results with and without mean feature.

    Parameters:
    -----------
    results_with_mean : dict
        Results from classification with all 4 features
    results_without_mean : dict
        Results from classification without mean feature
    """
    print("\n" + "="*70)
    print("COMPARISON: Classification with and without mean feature")
    print("="*70)

    print(f"\n{'k':<5} {'With Mean':<15} {'Without Mean':<15} {'Difference':<15}")
    print("-" * 60)

    for k in results_with_mean.keys():
        acc_with = results_with_mean[k]
        acc_without = results_without_mean[k]
        diff = acc_with - acc_without

        print(f"{k:<5} {acc_with:<15.4f} {acc_without:<15.4f} {diff:+.4f}")

    avg_with = np.mean(list(results_with_mean.values()))
    avg_without = np.mean(list(results_without_mean.values()))

    print("-" * 60)
    print(f"{'Avg':<5} {avg_with:<15.4f} {avg_without:<15.4f} {avg_with - avg_without:+.4f}")

    print("\nObservations:")
    if avg_with > avg_without:
        print("- Including the mean feature generally improves classification accuracy")
        print("- The mean FHR provides useful information for predicting pH levels")
    else:
        print("- Removing the mean feature does not significantly hurt performance")
        print("- Variability features (std, RMSSD, entropy) may be more discriminative")


# ============================================================================
# Main execution
# ============================================================================

def main():
    """
    Main function to run the complete CTG analysis pipeline.
    """
    print("="*70)
    print("CTG Signal Analysis and Classification")
    print("="*70)

    # Set the path to your dataset
    data_path = '/Users/user/Desktop/ds4health-c2-course/ctu-uhb-ctgdb/1.0.0'

    # Question 1: Load the dataset
    records = load_dataset(data_path)

    # Question 2: Filter out Cesarean deliveries
    records = filter_cesarean(records)

    # Question 3: Discard heavily zeroed signals
    records = filter_heavily_zeroed_signals(records, threshold=0.10)

    # Question 4: Remove zeros from retained signals
    records = remove_zeros_from_signals(records)

    # Question 5: Group by pH
    records = group_by_ph(records)

    # Question 6: Extract features
    features, labels = extract_features(records)

    # Question 7a: Train kNN with all features
    results_with_mean = train_knn_classifier(features, labels)

    # Question 7b: Train kNN without mean feature
    results_without_mean = train_knn_without_mean(features, labels)

    # Compare results
    compare_results(results_with_mean, results_without_mean)

    print("\n" + "="*70)
    print("Analysis complete!")
    print("="*70)


if __name__ == "__main__":
    main()
