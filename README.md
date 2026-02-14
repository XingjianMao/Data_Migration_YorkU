# Tool-6 Data Migration Pipeline

This repository contains a multi-step pipeline for **data migration experiments** with:
- **Compression-level experiments** (to find the best level per environment)
- A **compression-level predictor** (optional)
- **K-Prototypes clustering** (balanced or standard)
- End-to-end migration experiments under different network speeds

> This README is a cleaned-up version of the original notes in `ReadMe.md`.  

---

## Table of Contents
- [1. Create a dataset config](#1-create-a-dataset-config)
- [2. Run compression-level experiments](#2-run-compression-level-experiments)
- [3. Mark the optimal compression level](#3-mark-the-optimal-compression-level)
- [4. Train the compression-level predictor (optional)](#4-train-the-compression-level-predictor-optional)
- [5. Preprocess + build scaler](#5-preprocess--build-scaler)
- [6. Train clustering model (balanced or standard)](#6-train-clustering-model-balanced-or-standard)
- [7. Run migration experiments](#7-run-migration-experiments)
- [Notes](#notes)

---

## 1. Create a dataset config

Create a JSON config file for your dataset. Example:

```json
{
  "data_name": "airline_2018",
  "original_data_path": "/data/xingjian/data/new_data/shuffle/2018_shuffle.csv",
  "delimiter": ",",
  "preprocess_json_path": "/data/xingjian/data/encode_json/airline_2018.json",
  "training_set_save_path": "/home/xingjian/Tool-6/Project/Tool-6/data/k_proto_balance_train_0128/airline_2018_train.csv",
  "kp_clustered_data_save_path": "/home/xingjian/Tool-6/Project/Tool-6/data/k_proto_balance_train_0128/airline_2018_k_proto.csv",
  "scaler_path": "/data/xingjian/data/scalers/airline_2018.joblib",
  "Cluster_Num": 10,
  "Balance_kp_ratio": 20,
  "train_ratio": 10000,
  "random_seed": 42,
  "model_save_path": "/home/xingjian/Tool-6/Project/Tool-6/models-kp-balanced-0205/airline_2018",
  "data_type_list": {
    "FL_DATE": "others",
    "OP_CARRIER": "categorical",
    "OP_CARRIER_FL_NUM": "numerical",
    "ORIGIN": "others",
    "DEST": "others",
    "CRS_DEP_TIME": "numerical",
    "DEP_TIME": "numerical",
    "DEP_DELAY": "numerical",
    "TAXI_OUT": "numerical",
    "WHEELS_OFF": "numerical",
    "WHEELS_ON": "numerical",
    "TAXI_IN": "numerical",
    "CRS_ARR_TIME": "numerical",
    "ARR_TIME": "numerical",
    "ARR_DELAY": "numerical",
    "CANCELLED": "numerical",
    "CANCELLATION_CODE": "categorical",
    "DIVERTED": "numerical",
    "CRS_ELAPSED_TIME": "numerical",
    "ACTUAL_ELAPSED_TIME": "numerical",
    "AIR_TIME": "numerical",
    "DISTANCE": "numerical",
    "CARRIER_DELAY": "numerical",
    "WEATHER_DELAY": "numerical",
    "NAS_DELAY": "numerical",
    "SECURITY_DELAY": "numerical",
    "LATE_AIRCRAFT_DELAY": "numerical",
    "Unnamed: 27": "numerical"
  }
}
```

### Config fields

| Key | Meaning |
|---|---|
| `data_name` | Dataset name (any label you like) |
| `original_data_path` | Path to the original CSV |
| `delimiter` | CSV delimiter (e.g., `,`, `\t`, `;`) |
| `preprocess_json_path` | Path to the preprocessing JSON used to speed up preprocessing |
| `training_set_save_path` | Where to save the training set used for compression-level predictor training |
| `kp_clustered_data_save_path` | Where to save the K-Prototypes clustered data |
| `scaler_path` | Where to save/load the numerical scaler |
| `Cluster_Num` | Number of clusters for K-Prototypes |
| `Balance_kp_ratio` | Percent (or ratio) of training data used compared to the original dataset |
| `train_ratio` | Number of samples used to train the compression-level predictor (as used in your scripts) |
| `random_seed` | Random seed for sampling |
| `model_save_path` | Output path for clustering models |
| `data_type_list` | Column types: `numerical`, `categorical`, or `others` |

**`data_type_list` rule of thumb**
- `numerical`: columns with only numerical data
- `categorical`: columns with < 100 distinct values
- `others`: neither of the above

---

## 2. Run compression-level experiments

Run `Broad_Compress_Level_experiment_ver3.py` to compute transmission cost for each compression level under your environment.

In `main`, point `input_csv` to the raw dataset and set the output `.xlsx` path:

```python
if __name__ == "__main__":
    compress_columns_in_csv(
        input_csv="/data/xingjian/new_data/airline/2018.csv",
        output_xlsx="airline_2018_compress_level_experiment.xlsx",
    )
```

Repeat for each dataset you want to evaluate.

---

## 3. Mark the optimal compression level

Still in `Broad_Compress_Level_experiment_ver3.py`, run `highlight_optimal_levels()` to generate a modified `.xlsx` that highlights the best compression level.

```python
highlight_optimal_levels(
    "/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Raw_file_0327/airline_2018_compress_level_experiment.xlsx",
    "/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Modified_file_0327/airline_2018_compress_level_experiment.xlsx",
)
```

---

## 4. Train the compression-level predictor (optional)

Train a model to predict compression levels by running `Compresslevel_train.py`.

Set the folder that contains all **modified** `.xlsx` files from the previous step:

```python
folder_path = "/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Modified_file_0327"
```

---

## 5. Preprocess + build scaler

Run `preprocess_scaler.py` to compute preprocessing metadata and the scaler.

Update:

```python
config_path = "/home/xingjian/Tool-6/Project/Tool-6/config/reviews_1230_2345.json"
```

---

## 6. Train clustering model (balanced or standard)

Train K-Prototypes clustering:
- `kp_balance.py` for **balanced** K-Prototypes
- `kp_standard.py` for **standard** K-Prototypes

In either script, update the `config_path` to your dataset config JSON.

---

## 7. Run migration experiments

There are two main experiment entrypoints:

### A) Without compression-level predictor
Run:
- `main_new_ver10_without_compresslevelmodel_no_upperlowerlimit.py`

### B) With compression-level predictor
Run:
- `main_new_ver10_compresslevelmodel_entropy_2_noupperlowerlimit.py`

In the `main` function, update the following variables:

```python
config_path = "/home/xingjian/Tool-6/Project/Tool-6/config/airline_2018.json"
result_folder = "/home/xingjian/Tool-6/Project/Tool-6/results_new_ver10_compresslevel_entropy"
compress_file_save_path = "/home/xingjian/Tool-6/Project/Tool-6/data/compressed_data"

# Compression-level predictor model:
compresslevel_model_path = "/home/xingjian/Tool-6/Project/Tool-6/models-compresslevel/0129_Entropy/decision_tree_model_gzip.joblib"

target_path = "/data/xingjian/target"
target_ip = "127.0.0.1"
target_user = "xingjian"

model_name_list = ["DecisionTree", "GaussianNB"]

classify_process_num = 1
compress_process_num = 5
chunk_size = 100000

algorithm_list = ["gzip"]  # e.g. ["gzip", "zstd", "lz4"]
network_speed_list = [0.5, 1, 2, 3, 5, 7, 10, 12, 15]
```

### Parameter meanings

| Variable | Meaning |
|---|---|
| `config_path` | Path to the dataset config JSON |
| `result_folder` | Folder to save result `.txt` files |
| `compress_file_save_path` | Temporary folder to store compressed artifacts |
| `compresslevel_model_path` | Path to a trained compression-level predictor model |
| `target_path` | Destination folder where migrated files are sent |
| `target_ip` / `target_user` | Target host connection info |
| `model_name_list` | Classifier list used by the pipeline |
| `classify_process_num` | Number of clustering (classification) workers |
| `compress_process_num` | Number of compression workers |
| `algorithm_list` | Compression algorithms (e.g., `gzip`, `zstd`, `lz4`) |
| `network_speed_list` | Network speed settings used in experiments |

---

## Notes

- Keep your config files under a dedicated folder (e.g., `config/`) to stay organized.
- Prefer absolute paths in configs when running on shared servers.
- If your datasets use different delimiters, set `delimiter` correctly per dataset.

