import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dedup.near_duplicate_rows import find_near_duplicate_rows


input_path = "../datasets/aggressive/train_tables.jsonl"
output_path = "../datasets/aggressive/train_tables_near_deduplicated_rows0.50.jsonl"
similarity_threshold = 0.50  # Jaccard similarity threshold (0.0-1.0)
num_perm = 128  # Number of permutations for MinHash (higher = more accurate)
max_tables = 590000  # Limit for testing (set to None for all tables)

print(" Starting near-duplicate row detection...")
print(f" Input: {input_path}")
print(f" Output: {output_path}")
print(f" Similarity threshold: {similarity_threshold}")
print(f" MinHash permutations: {num_perm}")
print(f" Max tables: {max_tables if max_tables else 'All'}")
print("-" * 50)

result = find_near_duplicate_rows(
    input_path=input_path,
    output_path=output_path,
    similarity_threshold=similarity_threshold,
    num_perm=num_perm,
    max_tables=max_tables
)

print("\n" + "="*50)
print(" FINAL RESULTS")
print("="*50)
print(f" Total rows processed: {result['total_rows']}")
print(f" Unique rows kept: {result['unique_rows']}")
print(f"  Near-duplicate rows removed: {result['duplicate_rows']}")
print(f" Duplicate groups found: {result['duplicate_groups']}")
print(f" Tables with remaining rows: {result['tables_kept']}")
print(f" Output file: {result['output_path']}")
print(f" Similarity threshold used: {result['similarity_threshold']}")


dedup_rate = (result['duplicate_rows'] / result['total_rows']) * 100
print(f" Row deduplication rate: {dedup_rate:.2f}%")


