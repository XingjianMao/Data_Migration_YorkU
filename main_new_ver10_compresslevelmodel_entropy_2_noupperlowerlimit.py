import os
import sys
import time
import joblib
import pandas as pd
import lz4.frame
import gzip
import zstandard as zstd
import math
import csv
import subprocess
from sklearn.preprocessing import StandardScaler
import numpy as np
import gc
from datetime import datetime
import uuid
import shutil
import json
import resource
import random
import sklearn


from multiprocessing import Process, Queue, Event, Manager, Semaphore, Pool
from concurrent.futures import ThreadPoolExecutor


from scipy.stats import entropy

###############################################################################
# 1) Shannon Entropy Helper
###############################################################################
def compute_shannon_entropy(column):
    """
    Compute Shannon entropy (base=2) for the distribution of values in 'column'.
    """
    value_counts = column.value_counts(normalize=True)
    if not value_counts.empty:
        return entropy(value_counts, base=2)
    else:
        return 0.0

###############################################################################
# 2) File/Folder Helpers
###############################################################################
def file_size_in_mb(file_path):
    bytes_size = os.path.getsize(file_path)  # Get file size in bytes
    mb_size = bytes_size / (1024 * 1024)     # Convert bytes to MB
    return mb_size

def get_size(start_path):
    """
    Recursively compute folder size in bytes.
    """
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(start_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                total_size += os.path.getsize(fp)
    return total_size

def load_config(json_file):
    """
    Load experimental config JSON.
    """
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
    data_type_list = list(config["data_type_list"].values())
    return (
        data_name,
        original_data_path, 
        delimiter, 
        preprocess_json_path, 
        training_set_save_path, 
        cluster_num, 
        balance_kp_ratio, 
        train_ratio, 
        random_seed, 
        model_save_path, 
        kp_clustered_data_save_path, 
        scaler_path,
        data_type_list
    )

def get_folder_size(folder_path):
    """
    Compute size of 'folder_path' and remove files within it.
    Returns size in MB.
    """
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(folder_path):
        for filename in filenames:
            file_path = os.path.join(dirpath, filename)
            total_size += os.path.getsize(file_path)
            os.remove(file_path)
    return total_size / (1024 * 1024)

###############################################################################
# 3) Compression
###############################################################################
def compress(data, compression_algorithm, compress_level_list):
    """
    Compress the given DataFrame column by column, using the
    predicted compression levels in 'compress_level_list'.
    Returns a dict {column_index -> compressed_data}, plus total compress time.
    """
    start_time = time.time()
    compressed_columns = {}

    for i, column in enumerate(data.columns):
        compress_level = compress_level_list[i]
        column_data = data[column].tolist()
        # Insert column name as first row if you want
        column_data.insert(0, column)
        column_data = pd.DataFrame(column_data)

        csv_bytes = column_data.to_csv(index=False).encode()

        if compression_algorithm == 'lz4':
            compressed_data = lz4.frame.compress(csv_bytes, compression_level=compress_level)
            compressed_columns[i] = compressed_data
        elif compression_algorithm == 'gzip':
            compressed_data = gzip.compress(csv_bytes, compresslevel=compress_level)
            compressed_columns[i] = compressed_data
        elif compression_algorithm == 'zstd':
            cctx = zstd.ZstdCompressor(level=compress_level)
            compressed_data = cctx.compress(csv_bytes)
            compressed_columns[i] = compressed_data
        else:
            raise ValueError(f"Unsupported compression algorithm: {compression_algorithm}")

    end_time = time.time()
    compress_time = end_time - start_time
    return compressed_columns, compress_time

###############################################################################
# 4) Helper to Predict Compress Levels for a Group
###############################################################################
def predict_compress_levels_for_group(group, compresslevel_model, network_speed, data_type_list):

    shannon_entropy_list = []
    original_sizes_list = []
    sample_sizes_list = []

    sample_size = group.shape[0]  # number of rows

    for col in group.columns:
        col_data = group[col]

        # Memory usage in bytes
        original_size = col_data.memory_usage(deep=True)

        # Compute Shannon entropy
        s_entropy = compute_shannon_entropy(col_data)

        # Collect features
        shannon_entropy_list.append(s_entropy)
        original_sizes_list.append(original_size)
        sample_sizes_list.append(sample_size)


    # Build feature DataFrame
    features_df = pd.DataFrame({
        'Sample Size': sample_sizes_list,
        'Original Size (bytes)': original_sizes_list,
        'Shannon Entropy': shannon_entropy_list,
        'Data Type': data_type_list,
        'Network Speed (MB/s)': [network_speed]*len(group.columns),
    }, index=group.columns)

    # Predict compression levels for each column
    predicted_levels = compresslevel_model.predict(features_df)
    return predicted_levels.tolist()

def classify_module_kp_round_robin(
    input_queue, 
    output_queue, 
    filename, 
    record_path, 
    None_num, 
    cluster_num,
    compresslevel_model,    
    network_speed,
    data_type_list      
):
    """
    Round-robin classification + compress-level prediction.
    Distribute rows among clusters by row-index mod 'cluster_num',
    then compute the predicted compression levels for each group's columns.
    """
    total_time_cost = 0
    time_start_total = time.time()

    while True:
        obj = input_queue.get()
        if obj is None:
            break

        chunk = obj
        # Round-robin approach
        chunk['cluster'] = chunk.index % cluster_num
        grouped = chunk.groupby('cluster')

        for label, group in grouped:
            group = group.drop(columns=['cluster'])
            # Predict compress-level
            predicted_levels_list = predict_compress_levels_for_group(
                group,
                compresslevel_model,
                network_speed,
                data_type_list
            )
            # Send tuple
            output_queue.put((group, predicted_levels_list))

    # Send None signals to compressor
    for i in range(None_num):
        output_queue.put(None)

    print("classify module is done")

    time_end_total = time.time()
    total_time_cost = time_end_total - time_start_total

    with open(record_path, 'a') as file:
        file.write(f"Classify Total Time cost: {total_time_cost}\n")
    return

# 5B) Random classification
def classify_module_kp_random(
    input_queue, 
    output_queue, 
    filename, 
    record_path, 
    None_num, 
    random_seed, 
    cluster_num,
    compresslevel_model,    
    network_speed,
    data_type_list
):
    """
    Random classification + compress-level prediction.
    Distributes rows randomly into clusters, then for each group,
    predicts column-level compression levels using 'compresslevel_model'.
    """
    time_start_total = time.time()

    while True:
        obj = input_queue.get()
        if obj is None:
            break

        chunk = obj
        np.random.seed(random_seed)

        # Step 1: Random assignment to clusters
        chunk['cluster'] = np.random.randint(0, cluster_num, chunk.shape[0])
        grouped = chunk.groupby('cluster')

        for label, group in grouped:
            group = group.drop(columns=['cluster'])

            # Predict compress-level for 'group'
            predicted_levels_list = predict_compress_levels_for_group(
                group,
                compresslevel_model,
                network_speed,
                data_type_list
            )
            output_queue.put((group, predicted_levels_list))

    for i in range(None_num):
        output_queue.put(None)
    print("classify module is done")

    time_end_total = time.time()
    total_time_cost = time_end_total - time_start_total
    with open(record_path, 'a') as file:
        file.write(f"Classify Total Time cost: {total_time_cost}\n")
    return

# 5C) KP classification (existing row classifier) + compress-level
def classify_chunk_kp(chunk, meta_data, model, model_name):
    """
    Example classification function that uses a pre-trained model 
    (DecisionTree, GaussianNB, etc.) for row-level classification.
    """
    # Example import for your 'quick_encode_without_scaler' function:
    from preprocess_scaler import quick_encode_without_scaler

    time_start = time.time()

    if model_name in ['DecisionTree','GaussianNB']:
        df_preprocess, categorical = quick_encode_without_scaler(chunk, meta_data)
        predictions = model.predict(df_preprocess)
        chunk['cluster'] = predictions

    time_end = time.time()
    classify_time = time_end - time_start
    return chunk, classify_time

def classify_module_kp(
    input_queue, 
    output_queue, 
    encode_json, 
    model, 
    filename, 
    model_name,
    record_path, 
    None_num, 
    cluster_num, 
    chunk_size, 
    lower_limit_ratio, upper_limit_ratio,
    compresslevel_model,  
    network_speed,
    data_type_list   
):
    """
    Row-level classification using a separate (KP) model 
    and column-level compress-level prediction with 'compresslevel_model'.
    (No lower/upper limit logic.)
    """
    time_taken_classify = 0
    time_start_total = time.time()

    with open(encode_json, 'r') as f:
        metadata = json.load(f)

    while True:
        obj = input_queue.get()
        if obj is None:
            print(f"Classification Time: {time_taken_classify}")
            break

        chunk = obj
        # Classify by row
        labeled_data, class_time = classify_chunk_kp(chunk, metadata, model, model_name)
        time_taken_classify += class_time

        # Group by cluster label
        grouped = labeled_data.groupby('cluster')
        for label, group in grouped:
            group = group.drop(columns=['cluster'])

            # Always process group directly
            predicted_levels_list = predict_compress_levels_for_group(
                group,
                compresslevel_model,
                network_speed,
                data_type_list
            )
            output_queue.put((group, predicted_levels_list))

    print("stop putting data into queue")
    for i in range(None_num):
        output_queue.put(None)
    print("classify module is done")

    time_end_total = time.time()
    total_time_cost = time_end_total - time_start_total
    with open(record_path, 'a') as file:
        file.write(f"Classify Total Time cost: {total_time_cost}\n")
        file.write(f"Classify Only Time cost: {time_taken_classify}\n")
    return

###############################################################################
# 6) Compressor Worker
###############################################################################
def compress_worker_module(
    input_queue,
    save_path,
    alg,
    record_path,
    networkspeed,
    remote_file_path,
    remote_host,
    remote_username,
    worker_id,
    total_compress_worker_num
):
    """
    Worker that reads (data, predicted_levels_list) from the queue and compresses accordingly.
    Then it SCPs the compressed file to 'remote_host' with bandwidth limiting.
    """
    start_time = time.time()
    pid = str(os.getpid())
    save_folder = os.path.join(save_path, pid)

    time_start_total = time.time()
    wait_times = []
    time_compress_total = 0
    compress_wait_time = []
    compress_data_length = []
    last_predicted_levels_list = None

    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    while True:
        wait_start_time = time.time()
        data_obj = input_queue.get()
        wait_end_time = time.time()

        wait_times.append(wait_end_time - wait_start_time)

        if data_obj is None:
            # Done
            time_transfer_start = time.time()

            # Transfer local files to remote
            for filename in os.listdir(save_folder):
                file_path = os.path.join(save_folder, filename)
                remote_path = os.path.join(remote_file_path, filename)

                # Convert network speed to Kbit/s for 'scp -l'
                network_speed_kbits = math.ceil(networkspeed / total_compress_worker_num * 1024 * 8)
                cmd = [
                    "scp",
                    '-l', f'{network_speed_kbits}',
                    file_path,
                    f"{remote_username}@{remote_host}:{remote_file_path}"
                ]
                subprocess.run(cmd)

            time_transfer_end = time.time()
            time_transfer_cost = time_transfer_end - time_transfer_start
            break
        else:
            # data_obj should be: (group, predicted_levels_list)
            data, predicted_levels_list = data_obj
            num_rows = len(data) if hasattr(data, '__len__') else data.shape[0]
            compress_data_length.append(num_rows)

            time_compress_start = time.time()
            
            # Compress using predicted levels
            compressed_dic, compress_time = compress(data, alg, predicted_levels_list)

            last_predicted_levels_list = predicted_levels_list

            # Write out compressed data
            for key in compressed_dic:
                output_name = f'cluster_{worker_id}_compressed.{alg}'
                output_path = os.path.join(save_folder, output_name)
                compressed_data = compressed_dic[key]
                with open(output_path, 'ab') as f:
                    f.write(compressed_data)

            time_compress_end = time.time()
            time_compress = time_compress_end - time_compress_start
            compress_wait_time.append(time_compress)
            time_compress_total += time_compress
            gc.collect()

    time_end_total = time.time()
    time_total = time_end_total - time_start_total

    # Write logs
    with open(record_path, 'a') as file:
        file.write(f"Compress module {pid} time cost total: {time_total}\n")
        file.write(f"Compress module {pid} time cost compression only: {time_compress_total}\n")
        try:
            file.write(f"Compress module {pid} time cost for transfer only: {time_transfer_cost}\n")
        except:
            file.write(f"Compress module {pid} time cost for transfer only: 0\n")
        file.write(f"Compress module {pid} wait times for each interval: {wait_times}\n")
        file.write(f"Compress module {pid} compress times for each interval: {compress_wait_time}\n")
        file.write(f"Compress module {pid} compress data length (num of rows) for each interval: {compress_data_length}\n")
        if last_predicted_levels_list is not None:
            file.write(f"Compress module {pid} last received compress level: {last_predicted_levels_list}\n")


###############################################################################
# 7) Experiments (KP, Round-Robin, Random) w/ Compress-Level
###############################################################################

# 7A) KP Balanced Experiment
def kp_balanced_experiment(
    result_folder,
    encode_path,
    data_name,
    data_path,
    delimiter,
    chunk_size,
    model_name,
    algorithm,
    network_speed,
    model_path,
    classify_process_num,
    compress_process_num,
    compress_file_save_path,
    target_path,
    target_ip,
    target_user,
    cluster_num,
    compresslevel_model_path,
    data_type_list
):
    """
    Use the KP row-classification model + compress-level prediction.
    """
    original_file_size = file_size_in_mb(data_path)
    lower_limit_ratio = 0.1
    upper_limit_ratio = 2
    total_time_start = time.time()

    result_folder = os.path.join(
        result_folder,
        f'{data_name}_{model_name}_classifier{classify_process_num}_compressor{compress_process_num}_cluster{cluster_num}_chunksize{chunk_size}'
    )
    if not os.path.exists(result_folder):
        os.makedirs(result_folder)
    
    compress_save_path = os.path.join(
        compress_file_save_path, 
        f'{data_name}_{network_speed}_{algorithm}_{model_name}_{classify_process_num}_{compress_process_num}'
    )
    result_path = os.path.join(
        result_folder, 
        f"result_{model_name}_{algorithm}_{network_speed}_classifier{classify_process_num}_compresser{compress_process_num}.txt"
    )
    
    # Load row-classification model (KP)
    model = joblib.load(model_path)
    print(model.__getstate__()['_sklearn_version'])
    # Load compress-level model
    compresslevel_model = joblib.load(compresslevel_model_path)

    classify_queue = Queue()
    compress_queue = Queue()

    classify_process_list = []
    base_none_num_size = compress_process_num // classify_process_num
    remainder = compress_process_num % classify_process_num

    # Spawn classification processes
    for i in range(classify_process_num):
        if i < remainder:
            None_num = base_none_num_size + 1
        else: 
            None_num = base_none_num_size

        classify_process = Process(
            target=classify_module_kp,
            args=(
                classify_queue, 
                compress_queue, 
                encode_path, 
                model, 
                data_name, 
                model_name, 
                result_path, 
                None_num, 
                cluster_num, 
                chunk_size, 
                lower_limit_ratio, 
                upper_limit_ratio,
                compresslevel_model,           # <--- pass in the compress-level model
                (network_speed / compress_process_num),
                data_type_list # or just network_speed
            )
        )
        classify_process_list.append(classify_process)
        classify_process.start()

    # Spawn compression processes
    compress_transfer_list = []
    for i in range(compress_process_num):
        process = Process(
            target=compress_worker_module,
            args=(
                compress_queue, 
                compress_save_path, 
                algorithm, 
                result_path, 
                network_speed, 
                target_path, 
                target_ip, 
                target_user, 
                i, 
                compress_process_num
            )
        )
        compress_transfer_list.append(process)
        process.start()

    # Read the large CSV in chunks
    iterator1 = pd.read_csv(data_path, chunksize=chunk_size, delimiter=delimiter)

    for i, chunk in enumerate(iterator1):
        classify_queue.put(chunk)

    # Signal classification processes to stop
    classify_queue.put(None)
    for p in classify_process_list:
        p.join()

    # Wait for compression processes
    for p in compress_transfer_list:
        p.join()

    # Clean up
    classify_queue.close()
    classify_queue.join_thread()
    compress_queue.close()
    compress_queue.join_thread()

    total_time_end = time.time()
    total_time_cost = total_time_end - total_time_start
    compressed_size_total = get_size(compress_save_path)

    with open(result_path, 'a') as file:
        file.write(f"Total time cost: {total_time_cost}\n")
        file.write(f"Compressed file size: {str(compressed_size_total / (1024 * 1024))}\n")
        file.write(f"Original file size: {str(original_file_size)}\n")

    shutil.rmtree(compress_save_path)
    gc.collect()
    return

# 7B) Round-Robin Experiment
def roundrobin_experiment(
    result_folder,
    data_name,
    data_path,
    delimiter,
    chunk_size,
    algorithm,
    network_speed,
    classify_process_num,
    compress_process_num,
    compress_file_save_path,
    target_path,
    target_ip,
    target_user,
    cluster_num,
    compresslevel_model_path,
    data_type_list
):
    """
    Round-robin classification + compress-level prediction for each column 
    in each group.
    """
    compresslevel_model = joblib.load(compresslevel_model_path)
    original_file_size = file_size_in_mb(data_path)
    total_time_start = time.time()
    
    result_folder = os.path.join(
        result_folder,
        f'{data_name}_roundrobin_classifier{classify_process_num}_compressor{compress_process_num}_cluster{cluster_num}_chunksize{chunk_size}'
    )
    if not os.path.exists(result_folder):
        os.makedirs(result_folder)
    
    compress_save_path = os.path.join(
        compress_file_save_path, 
        f'{data_name}_{network_speed}_{algorithm}_roundrobin_{classify_process_num}_{compress_process_num}'
    )
    result_path = os.path.join(
        result_folder, 
        f"result_roundrobin_{algorithm}_{network_speed}_classifier{classify_process_num}_compresser{compress_process_num}.txt"
    )

    classify_queue = Queue()
    compress_queue = Queue()

    classify_process_list = []
    base_none_num_size = compress_process_num // classify_process_num
    remainder = compress_process_num % classify_process_num

    for i in range(classify_process_num):
        if i < remainder:
            None_num = base_none_num_size + 1
        else: 
            None_num = base_none_num_size

        classify_process = Process(
            target=classify_module_kp_round_robin,
            args=(
                classify_queue, 
                compress_queue, 
                data_name, 
                result_path, 
                None_num, 
                cluster_num,
                compresslevel_model,          
                (network_speed / compress_process_num),
                data_type_list
            )
        )
        classify_process_list.append(classify_process)
        classify_process.start()

    compress_transfer_list = []
    for i in range(compress_process_num):
        process = Process(
            target=compress_worker_module,
            args=(
                compress_queue, 
                compress_save_path, 
                algorithm, 
                result_path, 
                network_speed, 
                target_path, 
                target_ip, 
                target_user, 
                i, 
                compress_process_num
            )
        )
        compress_transfer_list.append(process)
        process.start()

    iterator1 = pd.read_csv(data_path, chunksize=chunk_size, delimiter=delimiter)
    for i, chunk in enumerate(iterator1):
        classify_queue.put(chunk)

    classify_queue.put(None)
    for p in classify_process_list:
        p.join()

    for p in compress_transfer_list:
        p.join()

    classify_queue.close()
    classify_queue.join_thread()
    compress_queue.close()
    compress_queue.join_thread()

    total_time_end = time.time()
    total_time_cost = total_time_end - total_time_start
    compressed_size_total = get_size(compress_save_path)

    with open(result_path, 'a') as file:
        file.write(f"Total time cost: {total_time_cost}\n")
        file.write(f"Compressed file size: {str(compressed_size_total / (1024 * 1024))}\n")
        file.write(f"Original file size: {str(original_file_size)}\n")
        file.write(f"Classify method: roundrobin\n")
        file.write(f"Compress algorithm: {algorithm}\n")
        file.write(f"Network speed: {str(network_speed)}\n")
        file.write(f"Classify worker num: {str(classify_process_num)}\n")
        file.write(f"Compress worker num: {str(compress_process_num)}\n")

    shutil.rmtree(compress_save_path)
    gc.collect()
    return

# 7C) Random Experiment
def random_experiment(
    result_folder,
    data_name,
    data_path,
    delimiter,
    chunk_size,
    algorithm,
    network_speed,
    classify_process_num,
    compress_process_num,
    compress_file_save_path,
    target_path,
    target_ip,
    target_user,
    cluster_num,
    compresslevel_model_path,
    data_type_list
):
    """
    Random classification experiment + compress-level prediction (Shannon entropy).
    """
    random_seed = 42
    compresslevel_model = joblib.load(compresslevel_model_path)
    original_file_size = file_size_in_mb(data_path)
    total_time_start = time.time()
    
    result_folder = os.path.join(
        result_folder,
        f'{data_name}_random_classifier{classify_process_num}_compressor{compress_process_num}_cluster{cluster_num}_chunksize{chunk_size}'
    )
    if not os.path.exists(result_folder):
        os.makedirs(result_folder)
    
    compress_save_path = os.path.join(
        compress_file_save_path, 
        f'{data_name}_{network_speed}_{algorithm}_random_{classify_process_num}_{compress_process_num}'
    )
    result_path = os.path.join(
        result_folder, 
        f"result_random_{algorithm}_{network_speed}_classifier{classify_process_num}_compresser{compress_process_num}.txt"
    )

    classify_queue = Queue()
    compress_queue = Queue()

    classify_process_list = []
    base_none_num_size = compress_process_num // classify_process_num
    remainder = compress_process_num % classify_process_num

    # Spawn classification processes
    for i in range(classify_process_num):
        if i < remainder:
            None_num = base_none_num_size + 1
        else:
            None_num = base_none_num_size

        classify_process = Process(
            target=classify_module_kp_random,
            args=(
                classify_queue, 
                compress_queue, 
                data_name, 
                result_path, 
                None_num, 
                random_seed, 
                cluster_num,
                compresslevel_model,
                (network_speed / compress_process_num),
                data_type_list
            )
        )
        classify_process_list.append(classify_process)
        classify_process.start()

    # Spawn compression processes
    compress_transfer_list = []
    for i in range(compress_process_num):
        process = Process(
            target=compress_worker_module,
            args=(
                compress_queue, 
                compress_save_path, 
                algorithm, 
                result_path, 
                network_speed, 
                target_path, 
                target_ip, 
                target_user, 
                i, 
                compress_process_num
            )
        )
        compress_transfer_list.append(process)
        process.start()

    # Feed CSV chunks
    iterator1 = pd.read_csv(data_path, chunksize=chunk_size, delimiter=delimiter)
    for i, chunk in enumerate(iterator1):
        classify_queue.put(chunk)

    # Signal end
    classify_queue.put(None)
    for p in classify_process_list:
        p.join()

    for p in compress_transfer_list:
        p.join()

    classify_queue.close()
    classify_queue.join_thread()
    compress_queue.close()
    compress_queue.join_thread()

    total_time_end = time.time()
    total_time_cost = total_time_end - total_time_start
    compressed_size_total = get_size(compress_save_path)

    with open(result_path, 'a') as file:
        file.write(f"Total time cost: {total_time_cost}\n")
        file.write(f"Compressed file size: {str(compressed_size_total / (1024 * 1024))}\n")
        file.write(f"Original file size: {str(original_file_size)}\n")
        file.write(f"Classify method: random\n")
        file.write(f"Compress algorithm: {algorithm}\n")
        file.write(f"Network speed: {str(network_speed)}\n")
        file.write(f"Classify worker num: {str(classify_process_num)}\n")
        file.write(f"Compress worker num: {str(compress_process_num)}\n")

    shutil.rmtree(compress_save_path)
    gc.collect()
    return

###############################################################################
# 8) Main
###############################################################################
def main_kp():

    

    config_path = "/home/xingjian/Tool-6/Project/Tool-6/config/airline_2018.json"
    result_folder = "/home/xingjian/Tool-6/Project/Tool-6/results_new_ver10_compresslevel_entropy"
    compress_file_save_path = "/home/xingjian/Tool-6/Project/Tool-6/data/compressed_data"
    
    # POINT THIS TO YOUR SHANNON-ENTROPY-BASED MODEL:
    compresslevel_model_path = "/home/xingjian/Tool-6/Project/Tool-6/models-compresslevel/0129_Entropy/decision_tree_model_gzip.joblib"
    
    target_path = '/data/xingjian/target'
    target_ip = '127.0.0.1'
    target_user = 'xingjian'

    model_name_list = ["DecisionTree", "GaussianNB"]

    classify_process_num = 1
    compress_process_num = 5
    chunk_size = 100000

    algorithm_list = ["gzip"]
    network_speed_list = [0.5, 1, 2, 3, 5, 7, 10, 12, 15]
    #[0.5, 1, 2, 3, 5, 7, 10, 12, 15]
    # Load config
    (
        data_name,
        original_data_path,
        delimiter,
        preprocess_json_path,
        training_set_save_path,
        cluster_num,
        balance_kp_ratio,
        train_ratio,
        random_seed,
        model_save_path,
        kp_clustered_data_save_path,
        scaler_path,
        data_type_list
    ) = load_config(config_path)

    
    for model_name in model_name_list:
       model_save_path = "/home/xingjian/Tool-6/Project/Tool-6/models-kp-balanced-0205/taxi_yellow_tripdata_2016-03"
       model_path = os.path.join(model_save_path, f"{model_name}.joblib")
       for algorithm in algorithm_list:
           for network_speed in network_speed_list:
               kp_balanced_experiment(result_folder, preprocess_json_path, data_name, original_data_path, delimiter, chunk_size, model_name, algorithm, network_speed, model_path, classify_process_num, compress_process_num, compress_file_save_path,target_path, target_ip, target_user, cluster_num, compresslevel_model_path, data_type_list)
               gc.collect()
    

    for algorithm in algorithm_list:
        for network_speed in network_speed_list:
            random_experiment(
                result_folder,
                data_name,
                original_data_path,
                delimiter,
                chunk_size,
                algorithm,
                network_speed,
                classify_process_num,
                compress_process_num,
                compress_file_save_path,
                target_path,
                target_ip,
                target_user,
                cluster_num,
                compresslevel_model_path, 
                data_type_list
            )
            gc.collect()
    
    
    for algorithm in algorithm_list:
        for network_speed in network_speed_list:
            roundrobin_experiment(
                result_folder,
                data_name,
                original_data_path,
                delimiter,
                chunk_size,
                algorithm,
                network_speed,
                classify_process_num,
                compress_process_num,
                compress_file_save_path,
                target_path,
                target_ip,
                target_user,
                cluster_num,
                compresslevel_model_path, 
                data_type_list
            )
            gc.collect()

if __name__ == "__main__":

    main_kp()