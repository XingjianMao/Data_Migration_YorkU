import pandas as pd
import numpy as np
import os

def highlight_optimal_levels(input_xlsx, output_xlsx):
    # Read the results DataFrame
    df = pd.read_excel(input_xlsx)
    
    # -----------------------------------------------------------
    # 1) Update "Process Time" calculation:
    #    Process Time = min(Compression Time (s), transfer time)
    # -----------------------------------------------------------
    # Define the network speeds (in MB/s)
    network_speeds = [0.1, 0.2, 0.5, 1, 1.5, 2, 2.5, 5, 10]
    
    for speed in network_speeds:
        # Transfer time in seconds = (Compressed Size in bytes) / (speed in bytes/sec)
        transfer_time = df['Compressed Size (bytes)'] / (speed * 1_000_000)
        
        # IMPORTANT: Use the "Compression Time (s)" column, not total compress time
        df[f'Process Time @ {speed}MBps'] = np.minimum(
            df['Compression Time (s)'],
            transfer_time
        )
    
    # -----------------------------------------------------------
    # 2) Identify minimal process-time rows per group
    # -----------------------------------------------------------
    # Group by these columns. Modify as needed for your scenario:
    group_cols = ['Random State', 'Column Name', 'Algorithm', 'Sample Size']
    grouped = df.groupby(group_cols)
    
    # min_indices_per_speed[speed] will hold the list of row-indices
    # with minimal process time for that speed
    min_indices_per_speed = {speed: [] for speed in network_speeds}
    
    for _, group in grouped:
        for speed in network_speeds:
            col_name = f'Process Time @ {speed}MBps'
            min_val = group[col_name].min()
            # Indices of rows with that minimal process time
            min_rows = group[group[col_name] == min_val].index.tolist()
            min_indices_per_speed[speed].extend(min_rows)
    
    # -----------------------------------------------------------
    # 3) Write results to Excel, highlighting the optimal rows
    # -----------------------------------------------------------
    with pd.ExcelWriter(output_xlsx, engine='xlsxwriter') as writer:
        # (a) Write the full DataFrame to the "Results" sheet
        df.to_excel(writer, index=False, sheet_name='Results')
        workbook = writer.book
        
        # Create a format for highlighting
        highlight_format = workbook.add_format({
            'bg_color': '#C6EFCE', 
            'font_color': '#006100'
        })
        
        # (b) For each speed, create a "Results_xMBps" sheet with highlighted minimal rows
        for speed in network_speeds:
            sheet_name = f'Results_{speed}MBps'
            df.to_excel(writer, index=False, sheet_name=sheet_name)
            ws = writer.sheets[sheet_name]
            
            # Highlight the minimal rows for this speed
            for row_index in min_indices_per_speed[speed]:
                # +1 offset for Excel’s header row
                excel_row = row_index + 1
                ws.set_row(excel_row, cell_format=highlight_format)
        
        # (c) Create an "Optimal_Only_xMBps" sheet containing only
        #     the minimal-process-time rows for each speed
        #
        # Adjust this list of columns to match the columns
        # in your new XLSX (including "LZ Complexity").
        original_cols = [
            'Column Name',
            'Algorithm',
            'Compression Level',
            'Metrics calculation Time (s)',
            'Classification Time (s)',
            'Compression Time (s)',
            'Total compress time',
            'Compressed Size (bytes)',
            'Original Size (bytes)',
            'Shannon Entropy',
            'LZ Complexity',            # <-- Added LZ Complexity
            'Data Type',
            'Sample Size',
            'Random State',
            'Ratio'
        ]
        
        for speed in network_speeds:
            # Get only rows that are optimal for this speed
            optimal_rows = df.loc[min_indices_per_speed[speed]].copy()
            
            # Include the speed-specific "Process Time" column
            speed_col = f'Process Time @ {speed}MBps'
            relevant_cols = original_cols + [speed_col]
            
            # Create the filtered DataFrame
            optimal_only_df = optimal_rows[relevant_cols].copy()
            
            # Add a column indicating the network speed (optional, but helpful)
            optimal_only_df['Network Speed (MB/s)'] = speed
            
            # Write this filtered DataFrame to a new sheet
            sheet_name_opt = f'Optimal_Only_{speed}MBps'
            optimal_only_df.to_excel(writer, index=False, sheet_name=sheet_name_opt)
    
    print("All processing complete. Check the new sheets for highlighted optimal rows.")

# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
highlight_optimal_levels(
    '/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Raw_file_0327/airline_2018_compress_level_experiment.xlsx',
    '/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Modified_file_0327/airline_2018_compress_level_experiment.xlsx'
)

highlight_optimal_levels(
    '/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Raw_file_0327/climate_north_compress_level_experiment.xlsx',
    '/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Modified_file_0327/climate_north_compress_level_experiment.xlsx'
)

highlight_optimal_levels(
    '/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Raw_file_0327/parking_Parking_Violations_Issued_-_Fiscal_Year_2017_compress_level_experiment.xlsx',
    '/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Modified_file_0327/parking_Parking_Violations_Issued_-_Fiscal_Year_2017_compress_level_experiment.xlsx'
)

highlight_optimal_levels(
    '/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Raw_file_0327/sofia_2018-12_bme280sof_compress_level_experiment.xlsx',
    '/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Modified_file_0327/sofia_2018-12_bme280sof_compress_level_experiment.xlsx'
)

highlight_optimal_levels(
    '/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Raw_file_0327/taxi_yellow_tripdata_2016-03_compress_level_experiment.xlsx',
    '/home/xingjian/Tool-6/Project/Tool-6/compress_level_train/Modified_file_0327/taxi_yellow_tripdata_2016-03_compress_level_experiment.xlsx'
)