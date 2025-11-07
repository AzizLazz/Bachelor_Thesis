#!/bin/bash

# Entity Linking Evaluation Script for TURL2 Checkpoints
# This script runs entity linking evaluation on all your trained checkpoints

echo "=== TURL2 Entity Linking Evaluation ==="
echo "This script will evaluate your trained models on the entity linking downstream task"
echo ""

# Set up paths
SCRIPT_DIR="/home/lazzem/projects/bachelor/TURL2"
DATA_DIR="/home/lazzem/projects/bachelor/TURL2/data/wikitables_v2"
OUTPUT_DIR="/home/lazzem/projects/bachelor/TURL2/EL_evaluation_results"

# Check if data directory exists
if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: Data directory $DATA_DIR does not exist!"
    echo "Please ensure you have the wikitables_v2 dataset in the correct location."
    echo "The dataset should contain:"
    echo "  - entity_vocab.txt"
    echo "  - dbpedia_type_vocab.txt" 
    echo "  - test_own.table_entity_linking.json"
    echo "  - train_tables_near_deduplicated_rows0.85.jsonl"
    echo "  - dev_tables_near_deduplicated_rows0.85.jsonl"
    echo ""
    echo "You may need to download or prepare the dataset first."
    exit 1
fi

# Check if required files exist
REQUIRED_FILES=(
    "entity_vocab.txt"
    "dbpedia_type_vocab.txt"
    "test_own.table_entity_linking.json"
)

for file in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$DATA_DIR/$file" ]; then
        echo "WARNING: Required file $DATA_DIR/$file not found!"
        echo "Entity linking evaluation may fail without this file."
    fi
done

echo "Data directory found: $DATA_DIR"
echo "Output directory: $OUTPUT_DIR"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Change to script directory
cd "$SCRIPT_DIR"

# Run the evaluation script
echo "Starting entity linking evaluation..."
echo "This may take several minutes depending on your hardware."
echo ""

python evaluate_EL_checkpoints.py \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --config_name "configs/table-base-config_v2.json" \
    --mode 0 \
    --per_gpu_eval_batch_size 10 \
    --device "cuda" \
    --checkpoint_dirs \
        "output/original_3epoch_ready" \
        "output/original_3epoch_ready2" \
        "output/exact_3epoch_ready" \
        "output/exact_3epoch_ready2" \
        "output/row_3epoch_ready" \
        "output/row_3epoch_ready2" \
        "output/row_3epoch_ready3" \
        "output/near_dup_3epoch_ready" \
        "output/near_dup_row_3epoch_ready"

echo ""
echo "=== Evaluation Complete ==="
echo "Results saved to: $OUTPUT_DIR"
echo "Check EL_evaluation_summary.json for a comparison of all models"
echo ""
echo "Your trained models were evaluated on different datasets:"
echo "  - original_3epoch_ready: Original dataset"
echo "  - exact_3epoch_ready: Exact duplicate removal"
echo "  - row_3epoch_ready: Row-level duplicate removal" 
echo "  - near_dup_3epoch_ready: Near duplicate removal"
echo "  - near_dup_row_3epoch_ready: Near duplicate row removal"
echo ""
echo "The entity linking task evaluates how well your models can:"
echo "  - Link table cell mentions to knowledge base entities"
echo "  - Use entity names, descriptions, and types for disambiguation"
echo "  - Handle different entity linking modes (name+description+type)"














