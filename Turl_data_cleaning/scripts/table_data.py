import json
import pandas as pd

input_path = "data/train_tables.jsonl"

input_path_dup = "data/train_tables_deduplicated.jsonl"

input_path_row_dup = "data/train_tables_deduplicated_rows.jsonl"

sample = []
sample1 = []
sample2 = []

with open(input_path, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i >= 12:  # adjust how many examples you want
            break
        table = json.loads(line)
        sample.append(table)

# Convert the specific table’s content to a DataFrame
first_table = sample[7]
rows = [[cell["text"] for cell in row] for row in first_table["tableData"]]
headers = first_table["processed_tableHeaders"]

df = pd.DataFrame(rows, columns=headers)
print(f"{first_table['pgTitle']}")

print(df)

with open(input_path_dup, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i >= 12:  # adjust how many examples you want
            break
        table = json.loads(line)
        sample1.append(table)

# Convert the specific table’s content to a DataFrame
first_table = sample[7]
rows = [[cell["text"] for cell in row] for row in first_table["tableData"]]
headers = first_table["processed_tableHeaders"]

df = pd.DataFrame(rows, columns=headers)
print(f"{first_table['pgTitle']}")

print(df)

with open(input_path_row_dup, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i >= 12:  # adjust how many examples you want
            break
        table = json.loads(line)
        sample2.append(table)

# Convert the specific table’s content to a DataFrame
first_table = sample[7]
rows = [[cell["text"] for cell in row] for row in first_table["tableData"]]
headers = first_table["processed_tableHeaders"]

df = pd.DataFrame(rows, columns=headers)
print(f"{first_table['pgTitle']}")

print(df)