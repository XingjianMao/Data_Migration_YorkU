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
import paramiko
from scp import SCPClient

###############################################################################
# 1) File/Folder Helpers
###############################################################################
def file_size_in_mb(file_path):
    """
    Return file size in MB.
    """
    bytes_size = os.path.getsize(file_path)
    mb_size = bytes_size / (1024 * 1024)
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
    # 'data_type_list' removed if no longer needed for compression-level prediction.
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
    Compute size of 'folder_path', remove files, return size in MB.
    """
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(folder_path):
        for filename in filenames:
            file_path = os.path.join(dirpath, filename)
            total_size += os.path.getsize(file_path)
            os.remove(file_path)
    return total_size / (1024 * 1024)

###############################################################################
# 2) Compression with a Fixed Level = 3
###############################################################################
def compress(data, compression_algorithm):
    """
    Compress the given DataFrame column by column with a fixed compression level = 3.
    Returns a dict {column_index -> compressed_data} plus the total compression time.
    """
    start_time = time.time()
    compressed_columns = {}

    for i, column in enumerate(data.columns):
        # Hardcoded compress level = 3
        compress_level = 3

        column_data = data[column].tolist()
        # Optionally insert column name as first row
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
# 3) Classification Modules (Row-Level) — No Compress-Level Prediction
###############################################################################
def classify_chunk_kp(chunk, meta_data, model, model_name):
    """
    Example classification function that uses a pre-trained model.
    Modify as needed for your row-level classification logic.
    """
    # If you use any custom preprocessing, e.g., 'quick_encode_without_scaler':
    from preprocess_scaler import quick_encode_without_scaler

    time_start = time.time()

    if model_name in ['DecisionTree','GaussianNB']:
        df_preprocess, categorical = quick_encode_without_scaler(chunk, meta_data)
        predictions = model.predict(df_preprocess)
        chunk['cluster'] = predictions

    time_end = time.time()
    classify_time = time_end - time_start
    return chunk, classify_time

def classify_module_kp_round_robin(
    input_queue, 
    output_queue, 
    filename, 
    record_path, 
    None_num, 
    cluster_num
):
    """
    Round-robin classification by row index mod cluster_num.
    (No compress-level prediction.)
    """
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
            # Just put the raw group in the queue (no compress-level).
            group = group.drop(columns=['cluster'])
            output_queue.put(group)

    # Signal the compress workers to stop
    for i in range(None_num):
        output_queue.put(None)

    print("classify module (round-robin) is done")

    time_end_total = time.time()
    total_time_cost = time_end_total - time_start_total

    with open(record_path, 'a') as file:
        file.write(f"Classify Total Time cost: {total_time_cost}\n")

def classify_module_kp_random(
    input_queue, 
    output_queue, 
    filename, 
    record_path, 
    None_num, 
    random_seed, 
    cluster_num
):
    """
    Random classification into cluster_num groups.
    (No compress-level prediction.)
    """
    time_start_total = time.time()

    while True:
        obj = input_queue.get()
        if obj is None:
            break

        chunk = obj
        np.random.seed(random_seed)

        chunk['cluster'] = np.random.randint(0, cluster_num, chunk.shape[0])
        grouped = chunk.groupby('cluster')

        for label, group in grouped:
            group = group.drop(columns=['cluster'])
            output_queue.put(group)

    for i in range(None_num):
        output_queue.put(None)
    print("classify module (random) is done")

    time_end_total = time.time()
    total_time_cost = time_end_total - time_start_total
    with open(record_path, 'a') as file:
        file.write(f"Classify Total Time cost: {total_time_cost}\n")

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
    lower_limit_ratio,  # kept in args for compatibility, not used
    upper_limit_ratio   # kept in args for compatibility, not used
):
    """
    Row-level classification using a separate (KP) model
    and sending chunks directly without size limits.
    """
    import time
    import json
    import pandas as pd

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

        # Group by cluster label and send directly
        grouped = labeled_data.groupby('cluster')
        for _, group in grouped:
            group = group.drop(columns=['cluster'])
            output_queue.put(group)

    print("stop putting data into queue")
    for _ in range(None_num):
        output_queue.put(None)
    print("classify module (KP) is done")

    time_end_total = time.time()
    total_time_cost = time_end_total - time_start_total
    with open(record_path, 'a') as file:
        file.write(f"Classify Total Time cost: {total_time_cost}\n")
        file.write(f"Classify Only Time cost: {time_taken_classify}\n")

###############################################################################
# 4) Compressor Worker (Uses Level=3 Always)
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
    Worker that reads data groups from the queue, compresses them with a
    fixed level=3, and then transfers the output to the remote host.
    """
    pid = str(os.getpid())
    save_folder = os.path.join(save_path, pid)

    time_start_total = time.time()
    wait_times = []
    time_compress_total = 0
    compress_wait_time = []
    compress_data_length = []
    
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    while True:
        wait_start_time = time.time()
        data_obj = input_queue.get()
        wait_end_time = time.time()

        wait_times.append(wait_end_time - wait_start_time)

        if data_obj is None:
            # Done. Transfer local files to remote
            time_transfer_start = time.time()

            for filename in os.listdir(save_folder):
                file_path = os.path.join(save_folder, filename)
                remote_path = os.path.join(remote_file_path, filename)

                # Convert network speed to Kbit/s for scp -l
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
            # data_obj is a DataFrame chunk
            data = data_obj
            num_rows = len(data) if hasattr(data, '__len__') else data.shape[0]
            compress_data_length.append(num_rows)

            time_compress_start = time.time()
            
            # Compress with fixed level=3
            compressed_dic, compress_time = compress(data, alg)

            # Write out compressed data
            for key in compressed_dic:
                output_name = f'cluster_{worker_id}_compressed.{alg}'
                output_path = os.path.join(save_folder, output_name)
                compressed_data = compressed_dic[key]
                with open(output_path, 'ab') as f:
                    f.write(compressed_data)

            time_compress_end = time.time()
            time_compress_this = time_compress_end - time_compress_start
            compress_wait_time.append(time_compress_this)
            time_compress_total += time_compress_this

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

###############################################################################
# 5) Experiments (KP, Round-Robin, Random) — Fixed Compress Level
###############################################################################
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
    cluster_num
):
    """
    Use the KP row-classification model. Compress with level=3.
    """
    original_file_size = file_size_in_mb(data_path)
    lower_limit_ratio = 0.1
    upper_limit_ratio = 2
    total_time_start = time.time()

    # Prepare result folder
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

    # Queues
    classify_queue = Queue()
    compress_queue = Queue()

    # Spawn classification processes
    classify_process_list = []
    base_none_num_size = compress_process_num // classify_process_num
    remainder = compress_process_num % classify_process_num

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
                upper_limit_ratio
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

    # Read CSV in chunks
    iterator1 = pd.read_csv(data_path, chunksize=chunk_size, delimiter=delimiter)
    for chunk in iterator1:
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
        file.write(f"Compressed file size:{compressed_size_total / (1024 * 1024)}\n")
        file.write(f"Original file size: {original_file_size}\n")
        file.write(f"Classify method: {model_name}\n")
        file.write(f"Compress algorithm: {algorithm}\n")
        file.write(f"Network speed: {network_speed}\n")
        file.write(f"Classify worker num: {classify_process_num}\n")
        file.write(f"Compress worker num: {compress_process_num}\n")
    shutil.rmtree(compress_save_path)
    gc.collect()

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
    cluster_num
):
    """
    Round-robin classification + fixed-level compression.
    """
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
                cluster_num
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
    for chunk in iterator1:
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
        file.write(f"Compressed file size:{compressed_size_total / (1024 * 1024)}\n")
        file.write(f"Original file size: {original_file_size}\n")
        file.write(f"Classify method: roundrobin\n")
        file.write(f"Compress algorithm: {algorithm}\n")
        file.write(f"Network speed: {network_speed}\n")
        file.write(f"Classify worker num: {classify_process_num}\n")
        file.write(f"Compress worker num: {compress_process_num}\n")

    shutil.rmtree(compress_save_path)
    gc.collect()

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
    cluster_num
):
    """
    Random classification + fixed-level compression.
    """
    random_seed = 42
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
                cluster_num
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
    for chunk in iterator1:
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
        file.write(f"Compressed file size:{compressed_size_total / (1024 * 1024)}\n")
        file.write(f"Original file size: {original_file_size}\n")
        file.write(f"Classify method: random\n")
        file.write(f"Compress algorithm: {algorithm}\n")
        file.write(f"Network speed: {network_speed}\n")
        file.write(f"Classify worker num: {classify_process_num}\n")
        file.write(f"Compress worker num: {compress_process_num}\n")

    shutil.rmtree(compress_save_path)
    gc.collect()

###############################################################################
# 6) Main
###############################################################################
def main_kp():
    config_path = "/home/xingjian/Tool-6/Project/Tool-6/config/parking_Parking_Violations_Issued_-_Fiscal_Year_2017.json"
    result_folder = "/home/xingjian/Tool-6/Project/Tool-6/results_new_ver10_without_compresslevel"
    compress_file_save_path = "/home/xingjian/Tool-6/Project/Tool-6/data/compressed_data"
    
    # These can remain if you still need them:
    #target_path = '/eecs/research/datamining/xingjian/brain_experiment/data/target'
    #target_ip = 'brain.eecs.yorku.ca'
    #target_user = 'mao1998'
    
    target_path = '/data/xingjian/target'
    target_ip = '127.0.0.1'
    target_user = 'xingjian'
        
    #["DecisionTree", "GaussianNB"]
    model_name_list = ["DecisionTree"]
    classify_process_num = 1
    compress_process_num_list = [10]
    chunk_size_list = [100000]
    algorithm_list = ["gzip"]
    network_speed_list = [15]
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
        # Path to your row-classification model
        model_save_path = "/home/xingjian/Tool-6/Project/Tool-6/models-kp-0209/parking_Parking_Violations_Issued_-_Fiscal_Year_2017"
        model_path = os.path.join(model_save_path, f"{model_name}.joblib")

        for algorithm in algorithm_list:
            for network_speed in network_speed_list:
                for chunk_size in chunk_size_list:
                    for compress_process_num in compress_process_num_list:
                        kp_balanced_experiment(
                            result_folder,
                            preprocess_json_path,
                            data_name,
                            original_data_path,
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
                            cluster_num
                        )
                        gc.collect()
    
    
    for algorithm in algorithm_list:
        for network_speed in network_speed_list:
            for chunk_size in chunk_size_list:
                for compress_process_num in compress_process_num_list:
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
                        cluster_num
                    )
                    gc.collect()

    for algorithm in algorithm_list:
        for network_speed in network_speed_list:
            for chunk_size in chunk_size_list:
                for compress_process_num in compress_process_num_list:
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
                        cluster_num
                    )
                    gc.collect()
    

if __name__ == "__main__":
    main_kp()