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


def load_config(json_file):
    with open(json_file, 'r') as f:
        config = json.load(f)
    
    data_name = config.get("data_name")
    original_data_path = config.get("original_data_path")
    delimiter = config.get("delimiter")
    preprocess_json_path = config.get("preprocess_json_path")
    training_set_save_path = config.get("training_set_save_path")
    cluster_num = config.get("Cluster_Num")
    balance_kp_ratio = config.get("Balance_kp_ratio")
    train_ratio = config.get("train_ratio")
    random_seed = config.get("random_seed")
    model_save_path = config.get("model_save_path")
    kp_clustered_data_save_path = config.get("kp_clustered_data_save_path")
    scaler_path = config.get("scaler_path")

    return data_name, original_data_path, delimiter, preprocess_json_path, training_set_save_path, cluster_num, balance_kp_ratio, train_ratio, random_seed, model_save_path, kp_clustered_data_save_path, scaler_path


def create_training_set(input_csv, output_csv, sample_size, delimiter, random_seed):
    df = pd.read_csv(input_csv, delimiter=delimiter)

    if sample_size > len(df):
        print(f"Requested sample size {sample_size} is larger than available rows {len(df)}. Using full dataset.")
        sample_size = len(df)
    
    df_sample = df.sample(n=sample_size, random_state=random_seed)
    df_sample.to_csv(output_csv, index=False, sep=delimiter)
    
    print(f"Random sample of {sample_size} rows saved to {output_csv} with delimiter '{delimiter}', and random seed {random_seed}")


def elbow_method(train_data_path, delimiter, max_clusters, min_elements_percent, meta_data, scaler):
    df = pd.read_csv(train_data_path, delimiter=delimiter, header=0)
    df_preprocessed, categorical_column_indices = quick_encode(df, meta_data, scaler)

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

    cluster_candidates = cluster_candidates[:len(costs)]

    if costs:
        kneedle = KneeLocator(cluster_candidates, costs, curve="convex", direction="decreasing")
        optimal_cluster = kneedle.knee
    else:
        optimal_cluster = None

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

    for i, cost in enumerate(costs):
        plt.text(cluster_candidates[i], cost, f"{cost:.2f}", ha='center', va='bottom', fontsize=9)

    plot_path = "/home/xingjian/Tool-6/Project/Tool-6/data/plots"
    save_plot_path = os.path.join(plot_path, "elbow_method_plot.png")
    plt.savefig(save_plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Elbow method plot saved to: {save_plot_path}")
    if optimal_cluster:
        print(f"The optimal number of clusters is: {optimal_cluster}")
    else:
        print("No optimal cluster detected.")

    return optimal_cluster, costs


def k_prototypes_clustering(train_data_path, delimiter, n_clusters, meta_data, scaler):
    df = pd.read_csv(train_data_path, delimiter=delimiter, header=0)
    
    df_preprocessed, categorical_column_indices = quick_encode(df, meta_data, scaler)

    kproto = KPrototypes(n_clusters=n_clusters, init='Cao', verbose=2, random_state=42)
    labels = kproto.fit_predict(df_preprocessed, categorical=categorical_column_indices)

    df['cluster'] = labels
    return df


def train_classifier():

    
    config_path = "/home/xingjian/Tool-6/Project/Tool-6/config/reviews_1230_2345.json"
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


def train_kp():
    config_path = "/home/xingjian/Tool-6/Project/Tool-6/config/reviews_1230_2345.json"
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

    create_training_set(original_data_path, training_set_save_path, train_ratio, delimiter, random_seed)
    scaler = joblib.load(scaler_path)

    with open(preprocess_json_path, 'r') as f:
        meta_data = json.load(f)

    elbow_method(training_set_save_path, delimiter, cluster_num, balance_kp_ratio, meta_data, scaler)


if __name__ == "__main__":
    #elbow()
    train_kp()
    train_classifier()