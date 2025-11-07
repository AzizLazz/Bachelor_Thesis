import json
import hashlib
import pandas as pd

def normalize_row(row):
    """Normalize a table row to lowercase cleaned strings."""
    return [str(cell["text"]).strip().lower() for cell in row]

def normalize_headers(headers):
    """Normalize headers (column names)."""
    return [str(h).strip().lower() for h in headers]

def row_to_md5_hash(row, headers):
    """Hash normalized row + header using MD5."""
    combined = {
        "headers": normalize_headers(headers),
        "row": normalize_row(row)
    }
    row_str = json.dumps(combined, sort_keys=True)
    return hashlib.md5(row_str.encode()).hexdigest()

def extract_duplicate_rows_across_tables(input_path, max_tables=None):
    seen_row_hashes = set()
    cross_table_duplicates = []
    row_count = 0
    duplicate_row_count = 0
    cleaned_tables = []  

    with open(input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_tables is not None and i >= max_tables:
                break

            if i % 10000 == 0:
                print(i/10000)
            
            table = json.loads(line)
            table_id = table.get("_id")
            title = table.get("pgTitle", "")
            headers = table.get("processed_tableHeaders", [])
            new_rows = []

            for row_index, row in enumerate(table.get("tableData", [])):
                row_count += 1
                row_hash = row_to_md5_hash(row, headers)

                if row_hash in seen_row_hashes:
                    duplicate_row_count += 1
                    norm_row = normalize_row(row)
                    cross_table_duplicates.append((table_id, title, row_index, norm_row, row, headers))
                else:
                    seen_row_hashes.add(row_hash)
                    new_rows.append(row)

            # Only keep tables with remaining (unique) rows
            if new_rows:
                table["tableData"] = new_rows
                cleaned_tables.append(table)

    return {
        "duplicates": cross_table_duplicates,
        "total_rows": row_count,
        "duplicate_rows": duplicate_row_count,
        "tables_processed": i + 1,
        "deduplicated_tables": cleaned_tables
    }

def display_duplicate_rows(duplicate_rows):
    print("\n---  Cross-Table Duplicate Rows ---")
    for idx, (tid, title, row_index, norm_row, raw_row, headers) in enumerate(duplicate_rows):
        print(f"\n Duplicate {idx + 1}")
        print(f" Table ID: {tid}")
        print(f" Page Title: {title}")
        print(f" Row Index: {row_index}")
        print(f" Normalized Row: {norm_row}")

        try:
            row_text = [cell["text"] for cell in raw_row]
            if len(row_text) == len(headers):
                df = pd.DataFrame([row_text], columns=headers)
            else:
                df = pd.DataFrame([row_text])
                print(" Header mismatch — printing without column names.")
            print(df)
        except Exception as e:
            print(" Error displaying row:", e)

        print("-" * 80)

def write_deduplicated_rows_file(output_path, deduplicated_tables):
    with open(output_path, "w", encoding="utf-8") as f:
        for table in deduplicated_tables:
            f.write(json.dumps(table) + "\n")
    print(f"\n Deduplicated file written to: {output_path}")
