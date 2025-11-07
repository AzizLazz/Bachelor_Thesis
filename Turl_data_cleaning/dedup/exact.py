import json
import hashlib

def normalize_table(table):

    headers = [str(h).strip().lower() for h in table.get("processed_tableHeaders", [])]
    
    rows = [
        [str(cell["text"]).strip().lower() for cell in row]
        for row in table.get("tableData", [])
    ]
    return {"header": headers, "rows": sorted(rows)}

def table_to_hash(normalized_table):

    serialized = json.dumps(normalized_table, sort_keys=True)
    return hashlib.md5(serialized.encode()).hexdigest()

def deduplicate_tables(input_path, output_path, max_lines=None):
    seen_hashes = set()
    unique_count = 0
    duplicate_count = 0

    with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
        for i, line in enumerate(infile):
            if max_lines is not None and i >= max_lines:
                break

            if i % 20000 == 0:
                print(i/20000)

            table = json.loads(line)
            norm = normalize_table(table)
            h = table_to_hash(norm)

            if h not in seen_hashes:
                seen_hashes.add(h)
                outfile.write(json.dumps(table) + "\n")
                unique_count += 1
            else:
                duplicate_count += 1

    return {
        "read": i + 1,
        "unique": unique_count,
        "duplicates": duplicate_count,
        "output_path": output_path
    }
