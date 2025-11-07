import json
import re
from datasketch import MinHash, MinHashLSH
from collections import defaultdict

def tokenize_table(table):

    tokens = set()
    
    headers = table.get("processed_tableHeaders", [])
    for header in headers:
        if header:
            clean_header = re.sub(r'[^\w\s]', ' ', str(header).lower())
            words = clean_header.split()
            tokens.update(words)
    
    table_data = table.get("tableData", [])
    for row in table_data:
        for cell in row:
            if isinstance(cell, dict) and "text" in cell:
                cell_text = cell["text"]
                if cell_text:
                    clean_text = re.sub(r'[^\w\s]', ' ', str(cell_text).lower())
                    words = clean_text.split()
                    tokens.update(words)
    
    return tokens

def create_minhash_signature(tokens, num_perm=128):

    mh = MinHash(num_perm=num_perm)
    for token in tokens:
        mh.update(token.encode('utf-8'))
    return mh

def find_near_duplicates(input_path, output_path, similarity_threshold=0.8, num_perm=128, max_tables=None):

    print(f"Starting near-duplicate detection with similarity threshold: {similarity_threshold}")
    
    lsh = MinHashLSH(threshold=similarity_threshold, num_perm=num_perm)
    
    tables = []
    signatures = []
    table_ids = []
    
    print("Building LSH index...")
    with open(input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_tables is not None and i >= max_tables:
                break
                
            if i % 10000 == 0:
                print(f"Processing table {i}")
            
            table = json.loads(line)
            table_id = table.get("_id", f"table_{i}")
            
            tokens = tokenize_table(table)
            if not tokens:
                continue
                
            signature = create_minhash_signature(tokens, num_perm)
            
            tables.append(table)
            signatures.append(signature)
            table_ids.append(table_id)
            
            lsh.insert(table_id, signature)
    
    print(f"Indexed {len(tables)} tables")
    
    print("Finding near duplicates...")
    seen_tables = set()
    unique_tables = []
    duplicate_groups = defaultdict(list)
    total_duplicates = 0
    
    for i, (table, signature, table_id) in enumerate(zip(tables, signatures, table_ids)):
        if table_id in seen_tables:
            continue
            
        if i % 10000 == 0:
            print(f"Checking table {i}")
        
        similar_ids = lsh.query(signature)
        similar_ids = [tid for tid in similar_ids if tid != table_id]
        
        if similar_ids:
            group = [table_id] + similar_ids
            duplicate_groups[len(duplicate_groups)] = group
            
            unique_tables.append(table)
            seen_tables.update(group)
            total_duplicates += len(similar_ids)
        else:
            unique_tables.append(table)
            seen_tables.add(table_id)
    
    print("Writing deduplicated tables...")
    with open(output_path, "w", encoding="utf-8") as f:
        for table in unique_tables:
            f.write(json.dumps(table) + "\n")
    
    total_tables = len(tables)
    unique_count = len(unique_tables)
    duplicate_count = total_tables - unique_count
    
    print(f"\nNear-duplicate detection complete!")
    print(f"Total tables processed: {total_tables}")
    print(f"Unique tables kept: {unique_count}")
    print(f"Near-duplicate tables removed: {duplicate_count}")
    print(f"Output saved to: {output_path}")
    print(f"Duplicate groups found: {len(duplicate_groups)}")
    
    return {
        "total_tables": total_tables,
        "unique_tables": unique_count,
        "duplicate_tables": duplicate_count,
        "duplicate_groups": len(duplicate_groups),
        "output_path": output_path,
        "similarity_threshold": similarity_threshold
    }

def analyze_duplicate_groups(duplicate_groups, tables, table_ids):

    print("\nDuplicate Group Analysis:")
    for group_id, group in duplicate_groups.items():
        print(f"\nGroup {group_id + 1} ({len(group)} tables):")
        for table_id in group:
            if table_id in table_ids:
                idx = table_ids.index(table_id)
                table = tables[idx]
                title = table.get("pgTitle", "No title")
                print(f"  - {table_id}: {title}")


