import json
import re
from datasketch import MinHash, MinHashLSH
from collections import defaultdict

def tokenize_row(row, headers):
    tokens = set()
    
    for header in headers:
        if header:
            clean_header = re.sub(r'[^\w\s]', ' ', str(header).lower())
            words = clean_header.split()
            tokens.update(words)
    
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

def find_near_duplicate_rows(input_path, output_path, similarity_threshold=0.8, num_perm=128, max_tables=None):
    print(f"Starting near-duplicate row detection with similarity threshold: {similarity_threshold}")
    
    lsh = MinHashLSH(threshold=similarity_threshold, num_perm=num_perm)
    
    all_rows = []
    row_signatures = []
    row_metadata = []
    
    print("Building LSH index for rows...")
    with open(input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_tables is not None and i >= max_tables:
                break
                
            if i % 1000 == 0:
                print(f"Processing table {i}")
            
            table = json.loads(line)
            table_id = table.get("_id", f"table_{i}")
            table_title = table.get("pgTitle", "")
            headers = table.get("processed_tableHeaders", [])
            
            for row_index, row in enumerate(table.get("tableData", [])):
                tokens = tokenize_row(row, headers)
                if not tokens:
                    continue
                    
                signature = create_minhash_signature(tokens, num_perm)
                
                all_rows.append(row)
                row_signatures.append(signature)
                row_metadata.append((table_id, table_title, row_index, row, headers))
                
                row_id = f"{table_id}_row_{row_index}"
                lsh.insert(row_id, signature)
    
    print(f"Indexed {len(all_rows)} rows")
    
    print("Finding near-duplicate rows...")
    seen_rows = set()
    unique_rows_by_table = defaultdict(list)
    duplicate_groups = defaultdict(list)
    total_duplicates = 0
    
    for i, (row, signature, (table_id, table_title, row_index, original_row, headers)) in enumerate(zip(all_rows, row_signatures, row_metadata)):
        row_id = f"{table_id}_row_{row_index}"
        
        if row_id in seen_rows:
            continue
            
        if i % 10000 == 0:
            print(f"Checking row {i}")
        
        similar_ids = lsh.query(signature)
        similar_ids = [rid for rid in similar_ids if rid != row_id]
        
        if similar_ids:
            group = [row_id] + similar_ids
            duplicate_groups[len(duplicate_groups)] = group
            
            unique_rows_by_table[table_id].append(original_row)
            seen_rows.update(group)
            total_duplicates += len(similar_ids)
        else:
            unique_rows_by_table[table_id].append(original_row)
            seen_rows.add(row_id)
    
    print("Building deduplicated tables...")
    deduplicated_tables = []
    
    with open(input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_tables is not None and i >= max_tables:
                break
                
            table = json.loads(line)
            table_id = table.get("_id", f"table_{i}")
            
            if table_id in unique_rows_by_table:
                table["tableData"] = unique_rows_by_table[table_id]
                if table["tableData"]:
                    deduplicated_tables.append(table)
    
    print("Writing deduplicated tables...")
    with open(output_path, "w", encoding="utf-8") as f:
        for table in deduplicated_tables:
            f.write(json.dumps(table) + "\n")
    
    total_rows = len(all_rows)
    unique_rows = sum(len(rows) for rows in unique_rows_by_table.values())
    duplicate_rows = total_rows - unique_rows
    
    print(f"\nNear-duplicate row detection complete!")
    print(f"Total rows processed: {total_rows}")
    print(f"Unique rows kept: {unique_rows}")
    print(f"Near-duplicate rows removed: {duplicate_rows}")
    print(f"Output saved to: {output_path}")
    print(f"Duplicate groups found: {len(duplicate_groups)}")
    print(f"Tables with remaining rows: {len(deduplicated_tables)}")
    
    return {
        "total_rows": total_rows,
        "unique_rows": unique_rows,
        "duplicate_rows": duplicate_rows,
        "duplicate_groups": len(duplicate_groups),
        "tables_kept": len(deduplicated_tables),
        "output_path": output_path,
        "similarity_threshold": similarity_threshold
    }

def analyze_duplicate_groups(duplicate_groups, row_metadata):
    print("\nDuplicate Row Group Analysis:")
    for group_id, group in duplicate_groups.items():
        print(f"\nGroup {group_id + 1} ({len(group)} rows):")
        for row_id in group:
            if '_row_' in row_id:
                table_id, row_index = row_id.rsplit('_row_', 1)
                print(f"  - {row_id}: Table {table_id}, Row {row_index}")


