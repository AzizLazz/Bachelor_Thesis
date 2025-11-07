from transformers import BertForPreTraining, AutoTokenizer

model_name = "bert-base-uncased"
save_dir   = "./bert-base-uncased-pretrain"

model = BertForPreTraining.from_pretrained(model_name)
tok   = AutoTokenizer.from_pretrained(model_name)

model.save_pretrained(save_dir)
tok.save_pretrained(save_dir)

print(f"Saved pretraining checkpoint to: {save_dir}")