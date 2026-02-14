import os
import glob
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from joblib import dump

###############################################################################
# 1) Load Data
###############################################################################
def load_optimal_data_from_folder(folder_path):
    """
    Load data from all XLSX files in a folder. 
    We assume each file has multiple 'Optimal_Only_*' sheets.
    Returns a combined DataFrame with all the optimal rows.
    """
    all_data = []
    xlsx_files = glob.glob(os.path.join(folder_path, '*.xlsx'))
    
    for file in xlsx_files:
        xls = pd.ExcelFile(file)
        # Get sheet names that start with "Optimal_Only_"
        optimal_sheets = [
            sheet for sheet in xls.sheet_names 
            if sheet.startswith("Optimal_Only_")
        ]
        
        for sheet in optimal_sheets:
            df = pd.read_excel(file, sheet_name=sheet)
            all_data.append(df)
            
    if all_data:
        return pd.concat(all_data, ignore_index=True)
    else:
        return pd.DataFrame()

def filter_by_algorithm_and_level(data):
    """
    Ensure that compression levels are within valid ranges for each algorithm:
    - gzip: 1 to 9
    - zstd: 1 to 22
    """
    valid_data = data.copy()
    
    # For gzip
    gzip_mask = (valid_data['Algorithm'] == 'gzip')
    valid_data = valid_data[
        ~gzip_mask |
        ((valid_data['Compression Level'] >= 1) & (valid_data['Compression Level'] <= 9))
    ]
    
    # For zstd
    zstd_mask = (valid_data['Algorithm'] == 'zstd')
    valid_data = valid_data[
        ~zstd_mask |
        ((valid_data['Compression Level'] >= 1) & (valid_data['Compression Level'] <= 22))
    ]
    
    return valid_data

###############################################################################
# 2) Training Code (only Shannon Entropy, no LZ Complexity)
###############################################################################
def train_and_save_models(X, y, base_filename):
    """
    Given features X and target y, train DecisionTree, RandomForest, 
    and GaussianNB models and save them with the given base filename.
    """

    # We have one categorical feature in the example: Data Type
    categorical_features = ['Data Type']

    # The rest are numeric (including Shannon Entropy but NOT LZ Complexity)
    numeric_features = [
        'Sample Size',
        'Original Size (bytes)',
        'Shannon Entropy',
        'Network Speed (MB/s)'
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
            ('num', 'passthrough', numeric_features)
        ]
    )

    # Define models
    dt_model = Pipeline([
        ('preprocess', preprocessor),
        ('clf', DecisionTreeClassifier(random_state=42))
    ])

    rf_model = Pipeline([
        ('preprocess', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    nb_model = Pipeline([
        ('preprocess', preprocessor),
        ('clf', GaussianNB())
    ])

    # Split data for evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Decision Tree
    dt_model.fit(X_train, y_train)
    dt_score = dt_model.score(X_test, y_test)
    dt_filename = f"decision_tree_model_{base_filename}.joblib"
    dump(dt_model, dt_filename)
    print(f"[{base_filename}] Decision Tree test accuracy: {dt_score:.4f}")
    print(f"Model saved to {dt_filename}")

    # Train Random Forest
    rf_model.fit(X_train, y_train)
    rf_score = rf_model.score(X_test, y_test)
    rf_filename = f"random_forest_model_{base_filename}.joblib"
    dump(rf_model, rf_filename)
    print(f"[{base_filename}] Random Forest test accuracy: {rf_score:.4f}")
    print(f"Model saved to {rf_filename}")

    # Train GaussianNB
    nb_model.fit(X_train, y_train)
    nb_score = nb_model.score(X_test, y_test)
    nb_filename = f"gaussian_nb_model_{base_filename}.joblib"
    dump(nb_model, nb_filename)
    print(f"[{base_filename}] GaussianNB test accuracy: {nb_score:.4f}")
    print(f"Model saved to {nb_filename}")

if __name__ == '__main__':
    # Update folder_path to point to the XLSX files 
    # (with "Shannon Entropy" but WITHOUT "LZ Complexity")
    folder_path = '/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Modified_file_0327'

    # 1. Load the 'Optimal_Only_*' data from all XLSX files in the folder
    combined_data = load_optimal_data_from_folder(folder_path)
    
    if combined_data.empty:
        print("No optimal data found. Please check your folder path and input files.")
    else:
        # 2. Ensure compression levels are valid
        combined_data = filter_by_algorithm_and_level(combined_data)

        # Check that the needed column(s) exist
        if 'Shannon Entropy' not in combined_data.columns:
            print("Warning: 'Shannon Entropy' column not found in your data.")
            print("Please verify that your XLSX files contain this column.")
        
        # 3. Pick columns needed for features and the target.
        feature_cols = [
            'Sample Size',
            'Original Size (bytes)',
            'Shannon Entropy',
            'Data Type',
            'Network Speed (MB/s)'
        ]
        target_col = 'Compression Level'

        # 4. Drop rows that do not have these columns or the target
        combined_data = combined_data.dropna(subset=feature_cols + [target_col])

        # 5. Split by algorithm (gzip vs. zstd) to train separate models
        gzip_data = combined_data[combined_data['Algorithm'] == 'gzip'].copy()
        zstd_data = combined_data[combined_data['Algorithm'] == 'zstd'].copy()

        # -- Gzip subset --
        if not gzip_data.empty:
            X_gz = gzip_data[feature_cols]
            y_gz = gzip_data[target_col].astype(int)
            train_and_save_models(X_gz, y_gz, base_filename='gzip')

        # -- Zstd subset --
        if not zstd_data.empty:
            X_zst = zstd_data[feature_cols]
            y_zst = zstd_data[target_col].astype(int)
            train_and_save_models(X_zst, y_zst, base_filename='zstd')