import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dedup.near_duplicates import find_near_duplicates

# Configuration
input_path = "../datasets/near_dup/train_tables.jsonl"
output_path = "../datasets/near_dup/train_tables_near_deduplicated_0.80.jsonl"
similarity_threshold = 0.8  # Jaccard similarity threshold 
num_perm = 128  # Number of permutations for MinHash (higher = more accurate)
max_tables = 590000 

print(" Starting near-duplicate detection...")
print(f" Input: {input_path}")
print(f" Output: {output_path}")
print(f" Similarity threshold: {similarity_threshold}")
print(f" MinHash permutations: {num_perm}")
print(f" Max tables: {max_tables if max_tables else 'All'}")
print("-" * 50)

result = find_near_duplicates(
    input_path=input_path,
    output_path=output_path,
    similarity_threshold=similarity_threshold,
    num_perm=num_perm,
    max_tables=max_tables
)

print("\n" + "="*50)
print(" FINAL RESULTS")
print("="*50)
print(f" Total tables processed: {result['total_tables']}")
print(f" Unique tables kept: {result['unique_tables']}")
print(f"  Near-duplicate tables removed: {result['duplicate_tables']}")
print(f" Duplicate groups found: {result['duplicate_groups']}")
print(f" Output file: {result['output_path']}")
print(f" Similarity threshold used: {result['similarity_threshold']}")

# Calculate deduplication rate
dedup_rate = (result['duplicate_tables'] / result['total_tables']) * 100
print(f" Deduplication rate: {dedup_rate:.2f}%")


