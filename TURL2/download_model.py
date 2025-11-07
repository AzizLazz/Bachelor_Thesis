from transformers import AutoModel, AutoTokenizer

model_name = "bert-base-uncased"
save_dir = "./bert-base-uncased-local"

AutoModel.from_pretrained(model_name).save_pretrained(save_dir)
AutoTokenizer.from_pretrained(model_name).save_pretrained(save_dir)

print(f"Model saved to {save_dir}")
