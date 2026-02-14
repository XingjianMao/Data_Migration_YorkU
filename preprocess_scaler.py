import pandas as pd
import numpy as np
import json
import joblib
from sklearn.preprocessing import StandardScaler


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
    train_ratio = config.get("train_ratio")
    random_seed = config.get("random_seed")
    model_save_path = config.get("model_save_path")
    kp_clustered_data_save_path = config.get("kp_clustered_data_save_path")
    scaler_path = config.get("scaler_path")

    # Optionally return the values as a dictionary or tuple
    return data_name, original_data_path, delimiter, preprocess_json_path, training_set_save_path, cluster_num, balance_kp_ratio, train_ratio, random_seed, model_save_path, kp_clustered_data_save_path, scaler_path



def preprocess_and_save_metadata(df, json_path, scaler_path, nan_percent):
    metadata = {
        "categorical_columns": [],
        "numerical_columns": [],
        "dropped_columns": [],
        "nan_fill_values": {},
        "encoding_dict": {}
    }

    # Initialize a scaler for numerical columns
    scaler = StandardScaler()

    # Calculate threshold for dropping columns
    nan_threshold = nan_percent * len(df)

    # Identify categorical, numerical, and dropped columns
    for col in df.columns:
        if df[col].isna().sum() > nan_threshold:
            metadata["dropped_columns"].append(col)
            continue

        unique_values = df[col].dropna().unique()
        if len(unique_values) <= 100:
            encoding = {str(val): int(idx + 1) for idx, val in enumerate(unique_values)}
            df[col] = df[col].map(lambda x: encoding.get(str(x), 0)).astype(int)
            metadata["encoding_dict"][col] = encoding
            metadata["categorical_columns"].append(col)
        elif pd.to_numeric(df[col], errors='coerce').notna().all():
            metadata["numerical_columns"].append(col)
        else:
            metadata["dropped_columns"].append(col)

    # Drop unwanted columns
    df = df.drop(columns=metadata["dropped_columns"])

    # Fill NaN values and apply scaler to numerical columns
    numerical_data = df[metadata["numerical_columns"]].copy()
    for col in metadata["numerical_columns"]:
        mean_value = numerical_data[col].mean()
        numerical_data[col].fillna(mean_value, inplace=True)
        metadata["nan_fill_values"][col] = float(mean_value)

    # Fit the scaler and transform the numerical data
    numerical_data = scaler.fit_transform(numerical_data)
    df[metadata["numerical_columns"]] = numerical_data

    # Save the scaler
    joblib.dump(scaler, scaler_path)

    # Save metadata to JSON
    metadata = convert_to_serializable(metadata)
    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=4)

    return df

def convert_to_serializable(data):
    if isinstance(data, dict):
        return {str(key): convert_to_serializable(value) for key, value in data.items()}
    elif isinstance(data, list):
        return [convert_to_serializable(item) for item in data]
    elif isinstance(data, np.integer):
        return int(data)
    elif isinstance(data, np.floating):
        return float(data)
    elif isinstance(data, np.ndarray):
        return data.tolist()
    else:
        return data


def quick_encode(df, meta_data, scaler):

    df = df.drop(columns=meta_data["dropped_columns"], errors='ignore')

    # Apply encoding to categorical columns
    categorical_column_indices = []
    for col in meta_data["categorical_columns"]:
        if col in df:
            encoding = meta_data["encoding_dict"].get(col, {})
            df[col] = df[col].map(lambda x: encoding.get(str(x), 0)).astype(int)
            categorical_column_indices.append(df.columns.get_loc(col))

    # Fill NaN values in numerical columns
    for col in meta_data["numerical_columns"]:
        if col in df:
            df[col].fillna(meta_data["nan_fill_values"][col], inplace=True)

    # Apply scaler to numerical columns
    numerical_data = df[meta_data["numerical_columns"]]
    scaled_data = scaler.transform(numerical_data)
    df[meta_data["numerical_columns"]] = scaled_data

    return df, categorical_column_indices



def quick_encode_without_scaler(df, metadata):

    df = df.drop(columns=metadata["dropped_columns"], errors='ignore')


    categorical_column_indices = []
    for col in metadata["categorical_columns"]:
        if col in df:
            encoding = metadata["encoding_dict"].get(col, {})
            df[col] = df[col].map(lambda x: encoding.get(str(x), 0)).astype(int)

            categorical_column_indices.append(df.columns.get_loc(col))


    for col in metadata["numerical_columns"]:
        if col in df:
            df[col].fillna(metadata["nan_fill_values"][col], inplace=True)

    return df, categorical_column_indices



if __name__ == "__main__":

    config_path = "/home/xingjian/Tool-6/Project/Tool-6/config/reviews_1230_2345.json"
    data_name, original_data_path, delimiter, preprocess_json_path, training_set_save_path, cluster_num, balance_kp_ratio, train_ratio, random_seed, model_save_path, kp_clustered_data_save_path, scaler_path = load_config(config_path) 


    df = pd.read_csv(original_data_path ,delimiter=delimiter, header = 0)

    nan_drop_ratio = 0.2
    preprocess_and_save_metadata(df, preprocess_json_path, scaler_path, nan_drop_ratio)

    '''
    first_row = df.iloc[0]

    for column, value in first_row.items():
        print(f"{column}: {value}")
    '''