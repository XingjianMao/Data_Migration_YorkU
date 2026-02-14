import pandas as pd
import random
import lz4.frame
import gzip
import zstandard as zstd
import time
import os
import numpy as np
from queue import Queue  # Or multiprocessing.Queue, etc.
import math

###############################################################################
# Utility Functions
###############################################################################
def clear_queue(q):
    """
    Removes all items from the queue q.
    """
    while not q.empty():
        q.get()

def classify_module_kp_random(chunk, 
                              output_queue, 
                              random_seed, 
                              cluster_num):
    """
    Classifies rows in 'chunk' into 'cluster_num' random clusters 
    and records classification time. Also puts each group into 'output_queue'.
    Returns:
        total_time_cost (float): total time (in seconds) for the classification operation.
        chunk_times (list): list of times (in seconds) for processing each grouped subset (optional).
    """
    # Start timing for the entire chunk classification
    time_start_total = time.time()
    np.random.seed(random_seed)
    
    # Assign random cluster
    chunk['cluster'] = np.random.randint(0, cluster_num, chunk.shape[0])
    
    # Group by 'cluster'
    grouped = chunk.groupby('cluster')
    
    # (Optional) Track classification time per group
    chunk_times = []
    
    for _, group in grouped:
        group_start_time = time.time()
        
        # Drop the cluster column and enqueue
        group = group.drop(columns=['cluster'])
        output_queue.put(group)
        
        group_end_time = time.time()
        chunk_times.append(group_end_time - group_start_time)

    print("Random classify module is done")

    # End timing for the entire chunk classification
    time_end_total = time.time()
    total_time_cost = time_end_total - time_start_total
    
    return total_time_cost, chunk_times

def compress(data, compression_algorithm, compress_level, fd_list=[]):
    """
    Compresses each column of the given DataFrame using the specified
    compression algorithm and level. Returns a dictionary of compressed
    data and the total compression time.
    """
    start_time = time.time()
    compressed_columns = {}
    i = 0

    for column in data.columns:  
        # Convert column to CSV format before compression
        column_data = data[column].tolist()
        column_data.insert(0, column)
        column_data = pd.DataFrame(column_data)
        
        if compression_algorithm == 'lz4':
            compressed_data = lz4.frame.compress(
                column_data.to_csv(index=False).encode()
            )
            compressed_columns[i] = compressed_data

        elif compression_algorithm == 'gzip':
            compressed_data = gzip.compress(
                column_data.to_csv(index=False).encode(), 
                compresslevel=compress_level
            )
            compressed_columns[i] = compressed_data

        elif compression_algorithm == 'zstd':
            cctx = zstd.ZstdCompressor(level=compress_level)
            compressed_data = cctx.compress(
                column_data.to_csv(index=False).encode()
            )
            compressed_columns[i] = compressed_data

        else:
            raise ValueError(f"Unsupported compression algorithm: {compression_algorithm}")

        i += 1

    end_time = time.time()
    compress_time = end_time - start_time

    return compressed_columns, compress_time

def compute_shannon_entropy(series):
    """
    Computes the Shannon entropy (base 2) of the given pandas Series.
    """
    # Count frequencies for each distinct value (including NaN).
    counts = series.value_counts(dropna=False)
    probabilities = counts / counts.sum()
    # Shannon entropy (base 2)
    entropy = -(probabilities * np.log2(probabilities)).sum()
    return entropy

def compute_lz_complexity(series):
    """
    Computes the naive LZ complexity of the values in a pandas Series.
    The data is converted to a single string separated by spaces.
    
    NOTE: For very large strings, this naive approach can be slow.
    """
    # Convert the series to a single string (space-separated)
    s = series.astype(str).str.cat(sep=' ')
    n = len(s)
    if n == 0:
        return 0
    
    # Naive LZ parsing
    complexity = 1  # At least one phrase
    i = 0
    k = 1
    # Go through the string
    while k < n:
        # s[i:k+1] is our candidate substring
        substring = s[i:k+1]
        # Check if this substring has occurred previously in s[0:k]
        if s.find(substring, 0, k) == -1:
            # We found a new phrase
            complexity += 1
            i = k + 1
        k += 1
    return complexity

###############################################################################
# Main Function
###############################################################################
def compress_columns_in_csv(input_csv, output_xlsx):
    # Load CSV file
    data = pd.read_csv(input_csv, delimiter=',')  # Adjust delimiter if needed

    # Define the sample sizes and random states to iterate over
    sample_sizes = [5000, 10000, 20000, 30000, 40000, 50000, 70000, 100000]
    random_states = [49, 82, 109, 167, 235, 268, 298, 324, 345, 360, 421, 438, 456, 467, 489, 509, 512, 516, 524, 529, 540]

    # Initialize lists to store overall results
    column_names = []
    algorithms = []
    compress_levels = []
    compress_times = []
    compressed_sizes = []
    original_sizes = []
    sample_size_list = []
    random_state_list = []
    shannon_entropies = []
    original_calc_times = []
    data_types = []
    classification_times = []
    lz_complexities = []  # New: store LZ complexity

    # Define compression algorithms and their level ranges
    compression_algorithms = {
        'gzip': range(1, 10),
    }

    # Create an output queue
    output_queue = Queue()

    # Iterate over each sample size and random state
    for sample_size in sample_sizes:
        for random_state in random_states:
            # Randomly select rows from the CSV file as a 'chunk'
            sampled_data = data.sample(n=sample_size, random_state=random_state)

            # Classify this chunk and record classification time
            classification_time, chunk_times = classify_module_kp_random(
                chunk=sampled_data.copy(), 
                output_queue=output_queue, 
                random_seed=random_state, 
                cluster_num=5
            )

            # IMPORTANT: Clear the queue to prevent memory ballooning
            clear_queue(output_queue)

            # Compress each column with different compression levels and record details
            for column in sampled_data.columns:
                start_calc_time = time.time()
                
                # 1. Compute original memory usage
                original_size = sampled_data[column].memory_usage(deep=True)
                
                # 2. Compute Shannon Entropy
                entropy_val = compute_shannon_entropy(sampled_data[column])

                # 3. Compute LZ Complexity
                lz_val = compute_lz_complexity(sampled_data[column])

                # 4. Determine data type (simplified)
                if pd.api.types.is_numeric_dtype(sampled_data[column]):
                    data_type = "numerical"
                else:
                    data_type = "others"

                end_calc_time = time.time()
                original_calc_time = end_calc_time - start_calc_time

                # Try all algorithms/levels
                for algorithm, level_range in compression_algorithms.items():
                    for level in level_range:
                        # Extract data for the single column
                        column_data = sampled_data[[column]]

                        # Compress the column
                        compressed_cols, comp_time = compress(
                            data=column_data,
                            compression_algorithm=algorithm, 
                            compress_level=level
                        )

                        # Extract the compressed size (in bytes)
                        compressed_size = len(compressed_cols[0])

                        # Record the details
                        column_names.append(column)
                        algorithms.append(algorithm)
                        compress_levels.append(level)
                        compress_times.append(comp_time)
                        compressed_sizes.append(compressed_size)
                        original_sizes.append(original_size)
                        sample_size_list.append(sample_size)
                        random_state_list.append(random_state)
                        shannon_entropies.append(entropy_val)
                        original_calc_times.append(original_calc_time)
                        data_types.append(data_type)
                        classification_times.append(classification_time)
                        lz_complexities.append(lz_val)

    # Create a DataFrame to store all results
    results_df = pd.DataFrame({
        'Column Name': column_names,
        'Algorithm': algorithms,
        'Compression Level': compress_levels,
        'Metrics calculation Time (s)': original_calc_times,
        'Classification Time (s)': classification_times,
        'Compression Time (s)': compress_times,
        'Compressed Size (bytes)': compressed_sizes,
        'Original Size (bytes)': original_sizes,
        'Shannon Entropy': shannon_entropies,
        'LZ Complexity': lz_complexities,  # New column
        'Data Type': data_types,
        'Sample Size': sample_size_list,
        'Random State': random_state_list
    })

    # Optionally, compute derived metrics
    results_df["Total compress time"] = (
        results_df["Metrics calculation Time (s)"] 
        + results_df["Compression Time (s)"]
    )

    results_df["Ratio"] = (
        results_df["Total compress time"] 
        / results_df["Classification Time (s)"]
    )

    # Save to Excel
    results_df.to_excel(output_xlsx, index=False)
    print("Compression analysis completed and results saved to", output_xlsx)


# Example usage:
if __name__ == "__main__":
    compress_columns_in_csv(
        input_csv='/data/xingjian/new_data/airline/2018.csv',
        output_xlsx='airline_2018_compress_level_experiment.xlsx'
    )

    compress_columns_in_csv(
        input_csv='/data/xingjian/new_data/climate/north.csv',
        output_xlsx='climate_north_compress_level_experiment.xlsx'
    )

    compress_columns_in_csv(
        input_csv='/data/xingjian/new_data/parking/Parking_Violations_Issued_-_Fiscal_Year_2017.csv',
        output_xlsx='parking_Parking_Violations_Issued_-_Fiscal_Year_2017_compress_level_experiment.xlsx'
    )

    compress_columns_in_csv(
        input_csv='/data/xingjian/new_data/sofia/2018-12_bme280sof.csv',
        output_xlsx='sofia_2018-12_bme280sof_compress_level_experiment.xlsx'
    )

    compress_columns_in_csv(
        input_csv='/data/xingjian/new_data/taxi/yellow_tripdata_2016-03.csv',
        output_xlsx='taxi_yellow_tripdata_2016-03_compress_level_experiment.xlsx'
    )