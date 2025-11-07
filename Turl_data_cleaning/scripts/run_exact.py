import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dedup.exact import deduplicate_tables

result = deduplicate_tables(
    input_path="../datasets/Cleaning/train_tables.jsonl",
    output_path="../datasets/Cleaning/train_tables_deduplicated_30K.jsonl",
    max_lines=30000  # number of tables 
)

print("\n Deduplication complete.\n")
print(f" Total entries(tables) read: {result['read']}")
print(f" Unique tables written: {result['unique']}")
print(f"  Duplicates skipped: {result['duplicates']}")
print(f" Output saved to: {result['output_path']}")
