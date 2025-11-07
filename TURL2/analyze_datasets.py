
"""
Script to analyze training datasets and count:
- Number of tables
- Number of rows per dataset variant

Change the TARGET_DATASET_FOLDER and TARGET_FILENAME below to process different files.
"""

import json
import os
from pathlib import Path


TARGET_DATASET_FOLDER = "aggressive"  
TARGET_FILENAME = "train_tables_near_deduplicated_rows0.50.jsonl"  
# ============================================================================

def count_tables_and_rows(file_path):
    """Count the number of tables and total rows in a JSONL file."""
    num_tables = 0
    total_rows = 0
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                try:
                    table = json.loads(line)
                    num_tables += 1
                    
                    # Count rows 
                    if 'tableData' in table and isinstance(table['tableData'], list):
                        total_rows += len(table['tableData'])
                    
                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse JSON in {file_path}: {e}")
                    continue
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None, None
    
    return num_tables, total_rows

def get_variant_name(filename, dataset_folder):
    """Determine the variant name from filename and dataset folder."""
    if filename == 'train_tables.jsonl':
        if dataset_folder in ['original', 'original_quick']:
            return 'original'
        elif dataset_folder == 'near_dup':
            return 'original'  
        else:
            return 'original'
    elif filename == 'train_tables_cleaned.jsonl':
        return 'dedup_table'  # dedup tables
    elif filename == 'train_tables_cleaned_row.jsonl':
        return 'dedup_row'
    elif 'near_deduplicated_rows0.50' in filename:
        return 'near_dedup_row_0.50'
    elif 'near_deduplicated_rows0.85' in filename:
        return 'near_dedup_row_0.85'
    elif 'near_deduplicated_0.80' in filename:
        return 'near_dedup_table_0.80'  # near dedup tables
    else:
        # Fallback: use the filename without prefix/suffix
        return filename.replace('train_tables_', '').replace('.jsonl', '')

def main():
    # Find datasets directory
    script_dir = Path(__file__).parent
    datasets_dir = script_dir.parent / 'datasets'
    
    if not datasets_dir.exists():
        print(f"Error: Datasets directory not found at {datasets_dir}")
        return
    
   
    target_file = datasets_dir / TARGET_DATASET_FOLDER / TARGET_FILENAME
    
    if not target_file.exists():
        print(f"Error: File not found: {target_file}")
        print(f"\nAvailable folders in {datasets_dir}:")
        for subdir in sorted(datasets_dir.iterdir()):
            if subdir.is_dir():
                print(f"  - {subdir.name}")
                # List available train files in this folder
                train_files = list(subdir.glob('train_table*.jsonl'))
                if train_files:
                    for f in sorted(train_files):
                        print(f"    -> {f.name}")
        return
    
    print("=" * 80)
    print(f"Processing: {TARGET_DATASET_FOLDER}/{TARGET_FILENAME}")
    print("=" * 80)
    print(f"File path: {target_file}\n")
    
    # Process the file
    num_tables, total_rows = count_tables_and_rows(target_file)
    
    if num_tables is None:
        print("Error: Failed to process the file.")
        return
    
    # Get variant name
    variant_name = get_variant_name(TARGET_FILENAME, TARGET_DATASET_FOLDER)
    
    # Print results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print()
    print(f"Dataset folder: {TARGET_DATASET_FOLDER}")
    print(f"File: {TARGET_FILENAME}")
    print(f"Variant: {variant_name}")
    print(f"Number of tables: {num_tables:,}")
    print(f"Total rows: {total_rows:,}")
    if num_tables > 0:
        avg_rows = total_rows / num_tables
        print(f"Average rows per table: {avg_rows:.2f}")
    print()
    print("=" * 80)

if __name__ == '__main__':
    main()

