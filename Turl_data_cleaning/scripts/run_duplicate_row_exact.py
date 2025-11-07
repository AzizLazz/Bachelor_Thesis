import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dedup.exact_rows import (
    extract_duplicate_rows_across_tables,
    display_duplicate_rows,
    write_deduplicated_rows_file
)

input_path = "../datasets/Cleaning/train_tables.jsonl"
output_path = "../datasets/Cleaning/train_tables_deduplicated_rows10K.jsonl"
max_tables = 10000
log_duplicates = False
write_output_file = True

result = extract_duplicate_rows_across_tables(input_path, max_tables)

print(f"\n Processed {result['tables_processed']} tables.")
print(f" Total number of rows: {result['total_rows']}")
print(f" Duplicate rows found: {result['duplicate_rows']}")

if log_duplicates and result["duplicates"]:
    display_duplicate_rows(result["duplicates"])

if write_output_file:
    write_deduplicated_rows_file(output_path, result["deduplicated_tables"])
