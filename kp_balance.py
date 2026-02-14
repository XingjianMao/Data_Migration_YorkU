from classify import preprocess_flight, preprocess_nypd, preprocess_data_kp, preprocess_submissions, preprocess_100_k, preprocess_electronics
import pandas as pd
from sklearn.preprocessing import StandardScaler
import random
from kmodes.kprototypes import KPrototypes
from sklearn.cluster import KMeans
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from preprocess_scaler import preprocess_and_save_metadata, quick_encode, quick_encode_without_scaler
import json
import os
import matplotlib.pyplot as plt
from kneed import KneeLocator

import numpy as np
import pandas as pd

def _compute_gamma_kmodes_style(data_num, data_cat):
    """
    Compute an estimate for gamma the same way as the kmodes library does it:
      gamma = mean_num_var / (mean_cat_entropy + 1e-6)

    - mean_num_var:  Mean of column-wise variances of numerical features.
    - mean_cat_entropy: Mean of entropies of categorical columns.
    """
    # Compute mean numeric variance
    if data_num is None or data_num.shape[1] == 0:
        mean_num_var = 1.0
    else:
        # Variance per numeric column, then average
        mean_num_var = np.mean(np.var(data_num, axis=0))

    # Compute mean categorical entropy
    if data_cat is None or data_cat.shape[1] == 0:
        mean_cat_entropy = 1.0
    else:
        cat_entropy = []
        for j in range(data_cat.shape[1]):
            # Count frequencies of each category
            _, counts = np.unique(data_cat[:, j], return_counts=True)
            freqs = counts / data_cat.shape[0]
            # Entropy = - sum(p * log(p))
            entropy_j = -np.sum(freqs * np.log(freqs + 1e-6))
            cat_entropy.append(entropy_j)
        mean_cat_entropy = np.mean(cat_entropy)

    return mean_num_var / (mean_cat_entropy + 1e-6)

def k_prototypes(
    data, 
    categorical_indices, 
    n_clusters=3, 
    max_iter=100, 
    gamma=None, 
    random_state=None
):
    """
    A simple k-prototypes clustering implementation from scratch,
    using kmodes-style gamma computation if gamma is None.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        The dataset with mixed numeric and categorical columns.
    categorical_indices : list of int
        List of column indices (or names if DataFrame) that are categorical.
    n_clusters : int
        Number of clusters (fixed).
    max_iter : int
        Maximum number of iterations to run.
    gamma : float, optional
        Weighting factor for categorical mismatch. If None, uses kmodes-style estimate.
    random_state : int, optional
        For reproducible random initialization.

    Returns
    -------
    labels : np.ndarray of shape (n_samples,)
        Final cluster labels for each sample.
    prototypes : tuple of (num_centers, cat_centers)
        Numeric and categorical prototypes for each cluster.
    """

    # --- 1. Convert input to DataFrame if necessary ---
    if isinstance(data, np.ndarray):
        data = pd.DataFrame(data)

    all_columns = list(range(data.shape[1]))
    cat_indices = set(categorical_indices)
    num_indices = [i for i in all_columns if i not in cat_indices]

    # Extract numeric and categorical parts
    data_num = data.iloc[:, num_indices].to_numpy().astype(float) if num_indices else None
    data_cat = data.iloc[:, list(cat_indices)].to_numpy().astype(str) if cat_indices else None

    n_samples = data.shape[0]
    n_num_features = data_num.shape[1] if data_num is not None else 0
    n_cat_features = data_cat.shape[1] if data_cat is not None else 0

    # --- 2. If gamma is None, compute it like kmodes does ---
    if gamma is None:
        gamma = _compute_gamma_kmodes_style(data_num, data_cat)

    # --- 3. Random initialization of cluster prototypes ---
    rng = np.random.default_rng(random_state)
    init_indices = rng.choice(n_samples, size=n_clusters, replace=False)

    if data_num is not None:
        num_prototypes = data_num[init_indices].copy()
    else:
        num_prototypes = None

    if data_cat is not None:
        cat_prototypes = data_cat[init_indices].copy()
    else:
        cat_prototypes = None

    # Distance function: sum of squared numeric + gamma * Hamming for categorical
    def k_prototypes_distance(x_num, x_cat, c_num, c_cat, gamma):
        dist = 0.0
        if x_num is not None and c_num is not None:
            dist += np.sum((x_num - c_num) ** 2)
        if x_cat is not None and c_cat is not None:
            dist += gamma * np.sum(x_cat != c_cat)
        return dist

    # --- 4. Iterative optimization ---
    labels = np.zeros(n_samples, dtype=int)
    for _iter in range(max_iter):
        new_labels = np.zeros(n_samples, dtype=int)

        # Assign each sample to the nearest prototype
        for i in range(n_samples):
            x_num = data_num[i] if data_num is not None else None
            x_cat = data_cat[i] if data_cat is not None else None
            distances = [
                k_prototypes_distance(
                    x_num, x_cat,
                    num_prototypes[k] if num_prototypes is not None else None,
                    cat_prototypes[k] if cat_prototypes is not None else None,
                    gamma
                )
                for k in range(n_clusters)
            ]
            new_labels[i] = np.argmin(distances)

        # Check for convergence
        if np.all(labels == new_labels):
            break
        labels = new_labels

        # Update prototypes
        for k in range(n_clusters):
            cluster_indices = np.where(labels == k)[0]

            # Numeric center = mean
            if n_num_features > 0:
                if len(cluster_indices) > 0:
                    num_prototypes[k] = np.mean(data_num[cluster_indices], axis=0)
                else:
                    # If no points assigned, re-init randomly or leave as is
                    num_prototypes[k] = data_num[rng.choice(n_samples)]

            # Categorical center = mode
            if n_cat_features > 0:
                if len(cluster_indices) > 0:
                    modes = []
                    for j in range(n_cat_features):
                        col_vals, counts = np.unique(data_cat[cluster_indices, j], return_counts=True)
                        mode_val = col_vals[np.argmax(counts)]
                        modes.append(mode_val)
                    cat_prototypes[k] = modes
                else:
                    cat_prototypes[k] = data_cat[rng.choice(n_samples)]

    # Return final labels and prototypes
    return labels, (num_prototypes, cat_prototypes)

    
def load_config(json_file):
    with open(json_file, 'r') as f:
        config = json.load(f)
    
    # Extracting all parameters into local variables
    data_name = config.get("data_name")
    original_data_path = config.get("original_data_path")
    delimiter = config.get("delimiter")
    preprocess_json_path = config.get("preprocess_json_path")
    training_set_save_path = config.get("training_set_save_path")
    cluster_num = config.get("Cluster_Num")
    balance_kp_ratio = config.get("Balance_kp_ratio")
    train_ratio = config.get("train_ratio")  # Now represents the sample size (number of rows)
    random_seed = config.get("random_seed")
    model_save_path = config.get("model_save_path")
    kp_clustered_data_save_path = config.get("kp_clustered_data_save_path")
    scaler_path = config.get("scaler_path")

    # Optionally return the values as a dictionary or tuple
    return data_name, original_data_path, delimiter, preprocess_json_path, training_set_save_path, cluster_num, balance_kp_ratio, train_ratio, random_seed, model_save_path, kp_clustered_data_save_path, scaler_path


def create_training_set(input_csv, output_csv, sample_size, delimiter, random_seed):
    """
    Loads the original CSV file and extracts a random sample of `sample_size` rows.
    The sample is saved to `output_csv`.
    """
    # Load the CSV file into a DataFrame, considering the delimiter and header
    df = pd.read_csv(input_csv, delimiter=delimiter)
    
    # If the requested sample size is larger than the dataset, use the full dataset
    if sample_size > len(df):
        print(f"Requested sample size {sample_size} is larger than available rows {len(df)}. Using full dataset.")
        sample_size = len(df)
    
    # Get a random sample of the specified number of rows
    df_sample = df.sample(n=sample_size, random_state=random_seed)
    
    # Save the sample to a new CSV file, using the same delimiter and handling the header
    df_sample.to_csv(output_csv, index=False, sep=delimiter)
    
    print(f"Random sample of {sample_size} rows saved to {output_csv} with delimiter '{delimiter}', and random seed {random_seed}")


def elbow_method(train_data_path, delimiter, max_clusters, min_elements_percent, meta_data, scaler):
    # Load and preprocess the dataset
    df = pd.read_csv(train_data_path, delimiter=delimiter, header=0)
    df_preprocessed, categorical_column_indices = quick_encode(df, meta_data, scaler)

    # Define the range of cluster numbers
    max_cluster_num = max_clusters
    costs = []
    cluster_candidates = list(range(2, max_cluster_num + 1))

    for k in cluster_candidates:
        try:
            kproto = KPrototypes(n_clusters=k, init='Cao', verbose=2)
            kproto.fit_predict(df_preprocessed, categorical=categorical_column_indices)
            costs.append(kproto.cost_)
        except ValueError as e:
            print(f"Error occurred for k={k}: {e}")
            print("Stopping the clustering process and plotting the results obtained so far.")
            break

    # Adjust cluster candidates to match the length of costs
    cluster_candidates = cluster_candidates[:len(costs)]

    # Determine the optimal number of clusters using KneeLocator
    if costs:
        kneedle = KneeLocator(cluster_candidates, costs, curve="convex", direction="decreasing")
        optimal_cluster = kneedle.knee
    else:
        optimal_cluster = None

    # Plot the elbow curve
    plt.figure(figsize=(10, 6))
    plt.plot(cluster_candidates, costs, marker='o', label='Cost')
    if optimal_cluster:
        plt.axvline(optimal_cluster, color='r', linestyle='--', label=f'Optimal Cluster: {optimal_cluster}')
        plt.scatter(optimal_cluster, costs[cluster_candidates.index(optimal_cluster)], color='red', s=100, label='Elbow Point')
    plt.xlabel('Number of Clusters')
    plt.ylabel('Cost')
    plt.title('Elbow Method for Optimal k')
    plt.legend()
    plt.grid()

    # Annotate each point with its cost
    for i, cost in enumerate(costs):
        plt.text(cluster_candidates[i], cost, f"{cost:.2f}", ha='center', va='bottom', fontsize=9)

    # Save the plot
    plot_path = "/home/xingjian/Tool-6/Project/Tool-6/data/plots"
    save_plot_path = os.path.join(plot_path, "elbow_method_plot.png")
    plt.savefig(save_plot_path, dpi=300, bbox_inches='tight')
    plt.close()  # Close the plot to prevent it from displaying in the current session

    print(f"Elbow method plot saved to: {save_plot_path}")
    if optimal_cluster:
        print(f"The optimal number of clusters is: {optimal_cluster}")
    else:
        print("No optimal cluster detected.")

    return optimal_cluster, costs


def k_prototypes_clustering(train_data_path, delimiter, n_clusters, meta_data, scaler):
    df = pd.read_csv(train_data_path, delimiter=delimiter, header=0)
    
    # Encode the dataframe
    df_preprocessed, categorical_column_indices = quick_encode(df, meta_data, scaler)
    
    # Instead of kmodes' KPrototypes, use the custom function:
    labels, (num_centers, cat_centers) = k_prototypes(
        data=df_preprocessed, 
        categorical_indices=categorical_column_indices,
        n_clusters=n_clusters,
        max_iter=100, 
        gamma=None,      
        random_state=42
    )
    
    df['cluster'] = labels
    return df


def train_classifier():
    config_path = "/home/xingjian/Tool-6/Project/Tool-6/config/taxi_yellow_tripdata_2016-03.json"
    data_name, original_data_path, delimiter, preprocess_json_path, training_set_save_path, cluster_num, balance_kp_ratio, train_ratio, random_seed, model_save_path, kp_clustered_data_save_path, scaler_path = load_config(config_path) 

    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path)
    
    with open(preprocess_json_path, 'r') as f:
        meta_data = json.load(f)

    df = pd.read_csv(kp_clustered_data_save_path, delimiter=delimiter, header=0)

    X = df.drop(columns=['cluster'])  
    y = df['cluster'] 

    X_preprocessed, categorical_column_indices = quick_encode_without_scaler(X, meta_data)

    dt = DecisionTreeClassifier()
    gnb = GaussianNB()

    dt.fit(X_preprocessed, y)
    gnb.fit(X_preprocessed, y)

    joblib.dump(dt, os.path.join(model_save_path, 'DecisionTree.joblib'))
    joblib.dump(gnb, os.path.join(model_save_path, 'GaussianNB.joblib'))

    print("Model saved as DecisionTree.joblib")
    print("Model saved as GaussianNB.joblib")
    # Optionally, evaluate the model on the training set itself


def train_kp():
    config_path = "/home/xingjian/Tool-6/Project/Tool-6/config/taxi_yellow_tripdata_2016-03.json"
    data_name, original_data_path, delimiter, preprocess_json_path, training_set_save_path, cluster_num, balance_kp_ratio, train_ratio, random_seed, model_save_path, kp_clustered_data_save_path, scaler_path = load_config(config_path) 
    create_training_set(original_data_path, training_set_save_path, train_ratio, delimiter, random_seed)  
    scaler = joblib.load(scaler_path)

    with open(preprocess_json_path, 'r') as f:
        meta_data = json.load(f)

    df_clustered = k_prototypes_clustering(training_set_save_path, delimiter, cluster_num, meta_data, scaler)
    df_clustered.to_csv(kp_clustered_data_save_path, sep=delimiter, index=False)


def elbow():
    config_path = "/home/xingjian/Tool-6/Project/Tool-6/config/parking_Parking_Violations_Issued_-_Fiscal_Year_2017.json"
    data_name, original_data_path, delimiter, preprocess_json_path, training_set_save_path, cluster_num, balance_kp_ratio, train_ratio, random_seed, model_save_path, kp_clustered_data_save_path, scaler_path = load_config(config_path) 

    # Use the sample size (train_ratio) to create the training set.
    create_training_set(original_data_path, training_set_save_path, train_ratio, delimiter, random_seed)   

    scaler = joblib.load(scaler_path)

    with open(preprocess_json_path, 'r') as f:
        meta_data = json.load(f)

    elbow_method(training_set_save_path, delimiter, cluster_num, balance_kp_ratio, meta_data, scaler)


if __name__ == "__main__":
    elbow()
    train_kp()
    train_classifier()