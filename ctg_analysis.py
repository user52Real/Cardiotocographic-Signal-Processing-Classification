"""
CTG Signal Analysis for Digital Health Assignment
Course: Introduction to Digital Systems

This script processes cardiotocographic recordings to classify fetal health based on pH values.
It addresses all 7 questions from the programming assignment.
"""

import os
import numpy as np
import wfdb
from scipy import stats
from scipy.interpolate import interp1d
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Optional imports for advanced features
try:
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.naive_bayes import GaussianNB
    ADVANCED_CLASSIFIERS_AVAILABLE = True
except ImportError:
    ADVANCED_CLASSIFIERS_AVAILABLE = False

try:
    import pywt
    PYWT_AVAILABLE = True
except ImportError:
    PYWT_AVAILABLE = False


# ============================================================================
# QUESTION 1: Data Loading and Reading
# ============================================================================

def load_record_metadata(record_path):
    """
    Load metadata from a CTG record header file.
    
    Args:
        record_path (str): Path to the record (without extension)
    
    Returns:
        dict: Dictionary containing metadata including pH, delivery type, etc.
    """
    try:
        # Read the header file
        with open(f"{record_path}.hea", 'r') as f:
            lines = f.readlines()
        
        metadata = {
            'record_name': os.path.basename(record_path),
            'pH': None,
            'delivery_type': None,
            'BDecf': None,
            'Apgar1': None,
            'Apgar5': None
        }
        
        # Parse the header file for metadata
        for line in lines:
            line = line.strip()
            if line.startswith('#pH'):
                try:
                    metadata['pH'] = float(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line.startswith('#Deliv. type'):
                try:
                    metadata['delivery_type'] = int(line.split()[2])
                except (IndexError, ValueError):
                    pass
            elif line.startswith('#BDecf'):
                try:
                    metadata['BDecf'] = float(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line.startswith('#Apgar1'):
                try:
                    metadata['Apgar1'] = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line.startswith('#Apgar5'):
                try:
                    metadata['Apgar5'] = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
        
        return metadata
    except FileNotFoundError:
        return None


def load_ctg_signal(record_path):
    """
    Load the FHR (Fetal Heart Rate) signal from a CTG record.
    
    Args:
        record_path (str): Path to the record (without extension)
    
    Returns:
        numpy.array: FHR signal, or None if loading fails
    """
    try:
        # Read the signal using wfdb
        record = wfdb.rdrecord(record_path)
        
        # Extract FHR signal (usually the first channel)
        fhr_signal = record.p_signal[:, 0]
        
        return fhr_signal
    except Exception as e:
        print(f"Error loading signal from {record_path}: {e}")
        return None


def get_all_records(data_directory):
    """
    Get all record names from the dataset directory.
    
    Args:
        data_directory (str): Path to the directory containing CTG records
    
    Returns:
        list: List of record paths (without extensions)
    """
    records = []
    for file in os.listdir(data_directory):
        if file.endswith('.hea'):
            record_name = file[:-4]  # Remove .hea extension
            record_path = os.path.join(data_directory, record_name)
            records.append(record_path)
    
    return sorted(records)


# ============================================================================
# QUESTION 2: Filter by Delivery Type
# ============================================================================

def filter_vaginal_deliveries(records):
    """
    Filter records to include only normal vaginal deliveries.
    Delivery type 1 = vaginal delivery (exclude Cesarean sections)
    
    Args:
        records (list): List of record paths
    
    Returns:
        list: Filtered list of record paths for vaginal deliveries
    """
    vaginal_records = []
    
    for record_path in records:
        metadata = load_record_metadata(record_path)
        
        if metadata and metadata['delivery_type'] in [1,2]:
            vaginal_records.append(record_path)
    
    print(f"Question 2: Found {len(vaginal_records)} vaginal deliveries out of {len(records)} total records")
    
    return vaginal_records


# ============================================================================
# QUESTION 3: Remove Noisy Signals (>10% zeros)
# ============================================================================

def calculate_zero_percentage(signal):
    """
    Calculate the percentage of zero values in a signal.
    
    Args:
        signal (numpy.array): Input signal
    
    Returns:
        float: Percentage of zero values (0-100)
    """
    if signal is None or len(signal) == 0:
        return 100.0
    
    zero_count = np.sum(signal == 0)
    total_count = len(signal)
    
    return (zero_count / total_count) * 100


def filter_clean_signals(records, threshold=10.0):
    """
    Remove records with more than threshold% of zero values.
    
    Args:
        records (list): List of record paths
        threshold (float): Maximum allowed percentage of zeros (default: 10%)
    
    Returns:
        list: Filtered list of record paths with clean signals
    """
    clean_records = []
    
    for record_path in records:
        signal = load_ctg_signal(record_path)
        
        if signal is not None:
            zero_pct = calculate_zero_percentage(signal)
            
            if zero_pct <= threshold:
                clean_records.append(record_path)
    
    print(f"Question 3: Retained {len(clean_records)} clean signals out of {len(records)} records")
    print(f"            (removed {len(records) - len(clean_records)} records with >{threshold}% zeros)")
    
    return clean_records


# ============================================================================
# QUESTION 4: Handle Zero Values
# ============================================================================

def remove_zeros(signal):
    """
    Remove zero values from the signal (mandatory method).
    
    Args:
        signal (numpy.array): Input signal
    
    Returns:
        numpy.array: Signal with zeros removed
    """
    return signal[signal != 0]


def interpolate_zeros(signal):
    """
    Replace zero values using linear interpolation (optional method).
    
    Args:
        signal (numpy.array): Input signal
    
    Returns:
        numpy.array: Signal with zeros interpolated
    """
    if np.all(signal == 0):
        return signal
    
    # Create a copy to avoid modifying the original
    signal_copy = signal.copy()
    
    # Find indices of non-zero and zero values
    non_zero_indices = np.where(signal != 0)[0]
    zero_indices = np.where(signal == 0)[0]
    
    if len(non_zero_indices) < 2 or len(zero_indices) == 0:
        return signal_copy
    
    # Create interpolation function
    interp_func = interp1d(non_zero_indices, signal[non_zero_indices], 
                           kind='linear', fill_value='extrapolate')
    
    # Interpolate zero values
    signal_copy[zero_indices] = interp_func(zero_indices)
    
    return signal_copy


# ============================================================================
# QUESTION 5: Classify by pH Values
# ============================================================================

def classify_ph(ph_value):
    """
    Classify pH value as normal or abnormal.
    Normal pH: 7.2 to 7.35 (inclusive)
    
    Args:
        ph_value (float): pH value
    
    Returns:
        int: 1 for normal pH, 0 for abnormal pH, None if pH is missing
    """
    if ph_value is None:
        return None

    # Normal pH range: 7.20 to 7.35 (inclusive on both boundaries as per Question 5)
    return 1 if 7.2 <= ph_value <= 7.35 else 0


def create_labeled_dataset(records):
    """
    Create a dataset with pH labels for classification.
    
    Args:
        records (list): List of record paths
    
    Returns:
        tuple: (records_with_ph, ph_labels)
    """
    records_with_ph = []
    ph_labels = []
    
    for record_path in records:
        metadata = load_record_metadata(record_path)
        
        if metadata and metadata['pH'] is not None:
            ph_class = classify_ph(metadata['pH'])
            
            if ph_class is not None:
                records_with_ph.append(record_path)
                ph_labels.append(ph_class)
    
    normal_count = sum(ph_labels)
    abnormal_count = len(ph_labels) - normal_count
    
    print(f"Question 5: Created labeled dataset with {len(records_with_ph)} records")
    print(f"            Normal pH (7.2-7.35): {normal_count} records")
    print(f"            Abnormal pH: {abnormal_count} records")
    
    return records_with_ph, np.array(ph_labels)


# ============================================================================
# QUESTION 6: Feature Extraction
# ============================================================================

def calculate_rmssd(signal):
    """
    Calculate Root Mean Square of Successive Differences (RMSSD).
    
    Args:
        signal (numpy.array): Input signal
    
    Returns:
        float: RMSSD value
    """
    if len(signal) < 2:
        return 0.0
    
    successive_diffs = np.diff(signal)
    rmssd = np.sqrt(np.mean(successive_diffs ** 2))
    
    return rmssd


def calculate_shannon_entropy(signal):
    """
    Calculate Shannon entropy of the signal.
    
    Args:
        signal (numpy.array): Input signal
    
    Returns:
        float: Shannon entropy
    """
    if len(signal) == 0:
        return 0.0
    
    # Create histogram
    hist, _ = np.histogram(signal, bins=50)
    
    # Normalize to get probabilities
    hist = hist / np.sum(hist)
    
    # Remove zeros to avoid log(0)
    hist = hist[hist > 0]
    
    # Calculate Shannon entropy
    entropy = -np.sum(hist * np.log2(hist))
    
    return entropy


def calculate_sample_entropy(signal, m=2, r=0.2):
    """
    Calculate Sample Entropy (optional feature).
    
    Args:
        signal (numpy.array): Input signal
        m (int): Pattern length (default: 2)
        r (float): Tolerance (default: 0.2 * std)
    
    Returns:
        float: Sample entropy
    """
    if len(signal) < 10:
        return 0.0
    
    # Adjust tolerance based on signal std
    r = r * np.std(signal)
    
    def _maxdist(xi, xj):
        return np.max(np.abs(xi - xj))
    
    def _phi(m):
        N = len(signal)
        patterns = np.array([signal[i:i+m] for i in range(N - m + 1)])
        
        if len(patterns) == 0:
            return 0
        
        count = 0
        for i in range(len(patterns)):
            for j in range(len(patterns)):
                if i != j and _maxdist(patterns[i], patterns[j]) <= r:
                    count += 1
        
        return count / (len(patterns) * (len(patterns) - 1))
    
    phi_m = _phi(m)
    phi_m1 = _phi(m + 1)
    
    if phi_m == 0 or phi_m1 == 0:
        return 0.0
    
    return -np.log(phi_m1 / phi_m)


def calculate_permutation_entropy(signal, m=3, delay=1):
    """
    Calculate Permutation Entropy (optional feature).
    
    Args:
        signal (numpy.array): Input signal
        m (int): Embedding dimension (default: 3)
        delay (int): Time delay (default: 1)
    
    Returns:
        float: Permutation entropy
    """
    if len(signal) < m:
        return 0.0
    
    # Create embedded vectors
    N = len(signal) - (m - 1) * delay
    
    if N <= 0:
        return 0.0
    
    patterns = []
    for i in range(N):
        indices = [i + j * delay for j in range(m)]
        vector = signal[indices]
        pattern = tuple(np.argsort(vector))
        patterns.append(pattern)
    
    # Count pattern frequencies
    from collections import Counter
    pattern_counts = Counter(patterns)
    
    # Calculate probabilities
    total = len(patterns)
    probabilities = np.array([count / total for count in pattern_counts.values()])
    
    # Calculate permutation entropy
    pe = -np.sum(probabilities * np.log2(probabilities))
    
    return pe


def calculate_wavelet_features(signal, wavelet='haar', max_level=4):
    """
    Calculate Haar wavelet features (optional feature).
    Extract standard deviation at each decomposition level.
    
    Args:
        signal (numpy.array): Input signal
        wavelet (str): Wavelet type (default: 'haar')
        max_level (int): Maximum decomposition level (default: 4)
    
    Returns:
        list: Standard deviations at each level
    """
    if not PYWT_AVAILABLE:
        return []
    
    if len(signal) < 2**max_level:
        max_level = int(np.log2(len(signal)))
    
    if max_level < 1:
        return []
    
    coeffs = pywt.wavedec(signal, wavelet, level=max_level)
    
    # Calculate std dev for each level
    wavelet_features = [np.std(c) for c in coeffs]
    
    return wavelet_features


def extract_features(signal, include_optional=True):
    """
    Extract all features from a signal.
    
    Args:
        signal (numpy.array): Input signal
        include_optional (bool): Include optional features (default: True)
    
    Returns:
        dict: Dictionary of features
    """
    # Handle zeros using the mandatory method (removal) as specified in Question 4
    # This prevents zeros from affecting statistical calculations like mean and variance
    clean_signal = remove_zeros(signal)
    
    if len(clean_signal) < 10:
        # Not enough data after removing zeros
        return None
    
    features = {
        # Mandatory features
        'mean': np.mean(clean_signal),
        'std': np.std(clean_signal),
        'rmssd': calculate_rmssd(clean_signal),
        'shannon_entropy': calculate_shannon_entropy(clean_signal)
    }
    
    # Optional features
    if include_optional:
        try:
            features['sample_entropy'] = calculate_sample_entropy(clean_signal)
            features['permutation_entropy'] = calculate_permutation_entropy(clean_signal)
            
            # Wavelet features
            if PYWT_AVAILABLE:
                wavelet_stds = calculate_wavelet_features(clean_signal)
                for i, std_val in enumerate(wavelet_stds):
                    features[f'wavelet_std_level_{i}'] = std_val
        except Exception as e:
            print(f"Warning: Error calculating optional features: {e}")
    
    return features


# ============================================================================
# QUESTION 7: kNN Classification and Analysis
# ============================================================================

def create_feature_matrix(records, include_optional=True):
    """
    Create feature matrix for all records.
    
    Args:
        records (list): List of record paths
        include_optional (bool): Include optional features
    
    Returns:
        tuple: (feature_matrix, feature_names, valid_records)
    """
    all_features = []
    feature_names = None
    valid_records = []
    
    for record_path in records:
        signal = load_ctg_signal(record_path)
        
        if signal is not None:
            features = extract_features(signal, include_optional=include_optional)
            
            if features is not None:
                if feature_names is None:
                    feature_names = list(features.keys())
                
                all_features.append([features[name] for name in feature_names])
                valid_records.append(record_path)
    
    if len(all_features) == 0 or feature_names is None:
        print("Error: No features could be extracted from any records!")
        return None, None, []
    
    feature_matrix = np.array(all_features)
    
    print(f"Question 6: Extracted {len(feature_names)} features from {len(valid_records)} records")
    print(f"            Feature names: {', '.join(feature_names)}")
    
    return feature_matrix, feature_names, valid_records


def evaluate_knn_classifier(X, y, k_values=None, test_size=0.3, random_state=42):
    """
    Evaluate kNN classifier with different k values.
    
    Args:
        X (numpy.array): Feature matrix
        y (numpy.array): Labels
        k_values (list): List of k values to test (default: odd values from 3 to 41)
        test_size (float): Test set size (default: 0.3)
        random_state (int): Random seed (default: 42)
    
    Returns:
        dict: Dictionary with k values as keys and accuracies as values
    """
    if k_values is None:
        k_values = list(range(3, 42, 2))  # Odd values from 3 to 41
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = {}
    
    for k in k_values:
        # Train kNN classifier
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train_scaled, y_train)
        
        # Predict and calculate accuracy
        y_pred = knn.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        results[k] = accuracy
    
    return results


def compare_multiple_classifiers(X, y, test_size=0.3, random_state=42):
    """
    Compare multiple classifiers (optional).
    
    Args:
        X (numpy.array): Feature matrix
        y (numpy.array): Labels
        test_size (float): Test set size
        random_state (int): Random seed
    
    Returns:
        dict: Dictionary with classifier names and accuracies
    """
    if not ADVANCED_CLASSIFIERS_AVAILABLE:
        print("Advanced classifiers not available. Skipping comparison.")
        return {}
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define classifiers
    classifiers = {
        'kNN (k=7)': KNeighborsClassifier(n_neighbors=7),
        'SVM (RBF)': SVC(kernel='rbf', random_state=random_state),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state),
        'Decision Tree': DecisionTreeClassifier(random_state=random_state),
        'Naive Bayes': GaussianNB()
    }
    
    results = {}
    
    for name, clf in classifiers.items():
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = accuracy
    
    return results


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main function to execute all assignment questions.
    """
    print("="*80)
    print("CTG Signal Analysis - Digital Health Assignment")
    print("="*80)
    print()
    
    # Set the data directory
    data_directory = os.path.join("ctu-uhb-ctgdb", "1.0.0")
    
    if not os.path.exists(data_directory):
        print(f"Error: Data directory '{data_directory}' not found!")
        print("Please ensure the CTG database is in the current directory.")
        return
    
    # Question 1: Load all records
    print("QUESTION 1: Loading CTG records...")
    all_records = get_all_records(data_directory)
    print(f"            Found {len(all_records)} total records")
    print()
    
    # Question 2: Filter vaginal deliveries
    print("QUESTION 2: Filtering vaginal deliveries...")
    vaginal_records = filter_vaginal_deliveries(all_records)
    print()
    
    # Question 3: Remove noisy signals
    print("QUESTION 3: Removing noisy signals (>10% zeros)...")
    clean_records = filter_clean_signals(vaginal_records, threshold=10.0)
    print()
    
    # Question 5: Create labeled dataset (pH classification)
    print("QUESTION 5: Creating pH-labeled dataset...")
    labeled_records, ph_labels = create_labeled_dataset(clean_records)
    print()
    
    # Question 6: Extract features
    print("QUESTION 6: Extracting features...")
    print("            (Mandatory: mean, std, rmssd, shannon_entropy)")
    print("            (Optional: sample_entropy, permutation_entropy, wavelet features)")
    
    # Extract ONLY the 4 mandatory features as required by Question 7
    # Assignment specifies: "based on pH and the four mandatory features above"
    X_full, feature_names_full, valid_records = create_feature_matrix(labeled_records, include_optional=False)
    
    if X_full is None or len(valid_records) == 0:
        print("Error: Unable to extract features. Exiting...")
        return
    
    # Filter labels to match valid records
    valid_indices = [i for i, rec in enumerate(labeled_records) if rec in valid_records]
    y = ph_labels[valid_indices]
    
    print()
    
    # Question 7: kNN Classification
    print("QUESTION 7: kNN Classification Analysis...")
    print()

    # Part 1: Evaluate with the 4 mandatory features (including mean)
    print("Part 1: Evaluating kNN with the 4 mandatory features (mean, std, rmssd, shannon_entropy)...")
    k_values = list(range(3, 42, 2))  # Odd values: 3, 5, 7, ..., 39, 41
    results_with_mean = evaluate_knn_classifier(X_full, y, k_values=k_values)
    
    print("\nResults (k vs Accuracy):")
    print("-" * 40)
    for k, acc in results_with_mean.items():
        print(f"k = {k:2d}  |  Accuracy = {acc:.4f} ({acc*100:.2f}%)")
    
    best_k_with_mean = max(results_with_mean, key=results_with_mean.get)
    print(f"\nBest k (with mean): {best_k_with_mean} | Accuracy: {results_with_mean[best_k_with_mean]:.4f}")
    print()
    
    # Part 2: Evaluate without mean feature (as required by Question 7)
    print("Part 2: Evaluating kNN with 3 features (std, rmssd, shannon_entropy) - mean removed...")

    # Find mean feature index
    mean_idx = feature_names_full.index('mean')

    # Create feature matrix without mean (3 features remaining)
    X_no_mean = np.delete(X_full, mean_idx, axis=1)
    feature_names_no_mean = [f for f in feature_names_full if f != 'mean']
    
    results_without_mean = evaluate_knn_classifier(X_no_mean, y, k_values=k_values)
    
    print("\nResults (k vs Accuracy):")
    print("-" * 40)
    for k, acc in results_without_mean.items():
        print(f"k = {k:2d}  |  Accuracy = {acc:.4f} ({acc*100:.2f}%)")
    
    best_k_without_mean = max(results_without_mean, key=results_without_mean.get)
    print(f"\nBest k (without mean): {best_k_without_mean} | Accuracy: {results_without_mean[best_k_without_mean]:.4f}")
    print()
    
    # Comparison
    print("=" * 80)
    print("COMPARISON: 4 Features (with mean) vs 3 Features (without mean)")
    print("=" * 80)
    print(f"{'k':<5} {'4 Features':<15} {'3 Features':<15} {'Difference':<15}")
    print("-" * 80)
    for k in k_values:
        diff = results_without_mean[k] - results_with_mean[k]
        print(f"{k:<5} {results_with_mean[k]:>14.4f} {results_without_mean[k]:>14.4f} {diff:>+14.4f}")
    print()
    
    # Observation
    avg_diff = np.mean([results_without_mean[k] - results_with_mean[k] for k in k_values])
    if abs(avg_diff) < 0.01:
        observation = "The mean feature has minimal impact on classification accuracy."
    elif avg_diff > 0:
        observation = "Removing the mean feature slightly IMPROVES accuracy (unexpected!)."
    else:
        observation = "The mean feature contributes positively to classification accuracy."
    
    print(f"OBSERVATION: {observation}")
    print(f"Average accuracy difference: {avg_diff:+.4f}")
    print()
    
    # Optional: Compare multiple classifiers
    if ADVANCED_CLASSIFIERS_AVAILABLE:
        print("=" * 80)
        print("OPTIONAL: Comparing Multiple Classifiers")
        print("=" * 80)
        classifier_results = compare_multiple_classifiers(X_full, y)
        
        print("\nClassifier Comparison:")
        print("-" * 40)
        for clf_name, acc in sorted(classifier_results.items(), key=lambda x: x[1], reverse=True):
            print(f"{clf_name:<20} | Accuracy = {acc:.4f} ({acc*100:.2f}%)")
        print()
    
    # Save results to file
    print("Saving results to 'ctg_analysis_results.txt'...")
    with open('ctg_analysis_results.txt', 'w') as f:
        f.write("CTG Signal Analysis Results\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Total records: {len(all_records)}\n")
        f.write(f"Vaginal deliveries: {len(vaginal_records)}\n")
        f.write(f"Clean signals (<=10% zeros): {len(clean_records)}\n")
        f.write(f"Records with pH labels: {len(labeled_records)}\n")
        f.write(f"Valid records after feature extraction: {len(valid_records)}\n\n")
        
        f.write(f"Features extracted ({len(feature_names_full)}): {', '.join(feature_names_full)}\n\n")
        
        f.write("kNN Classification Results (WITH mean feature):\n")
        f.write("-" * 40 + "\n")
        for k, acc in results_with_mean.items():
            f.write(f"k = {k:2d}  |  Accuracy = {acc:.4f}\n")
        f.write(f"\nBest k: {best_k_with_mean} | Accuracy: {results_with_mean[best_k_with_mean]:.4f}\n\n")
        
        f.write("kNN Classification Results (WITHOUT mean feature):\n")
        f.write("-" * 40 + "\n")
        for k, acc in results_without_mean.items():
            f.write(f"k = {k:2d}  |  Accuracy = {acc:.4f}\n")
        f.write(f"\nBest k: {best_k_without_mean} | Accuracy: {results_without_mean[best_k_without_mean]:.4f}\n\n")
        
        f.write(f"Observation: {observation}\n")
        f.write(f"Average accuracy difference: {avg_diff:+.4f}\n\n")
        
        if ADVANCED_CLASSIFIERS_AVAILABLE and classifier_results:
            f.write("Classifier Comparison:\n")
            f.write("-" * 40 + "\n")
            for clf_name, acc in sorted(classifier_results.items(), key=lambda x: x[1], reverse=True):
                f.write(f"{clf_name:<20} | Accuracy = {acc:.4f}\n")
    
    print("Done! Results saved successfully.")
    print()
    print("=" * 80)
    print("Analysis Complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
