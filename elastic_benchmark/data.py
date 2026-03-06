import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

DATA_DIR = "./data"
DATASET_NAME = "wikitext"
DATASET_SUBSET = "wikitext-103-raw-v1"
TOKENIZER_NAME = "gpt2"
SEQ_LEN = 1024

def prepare_data():
    """Download, tokenize, and cache dataset."""
    os.makedirs(DATA_DIR, exist_ok=True)
    cache_path = os.path.join(DATA_DIR, "wikitext103_tokenized")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    
    if os.path.exists(cache_path):
        print(f"[DATA] Loading cached dataset from {cache_path}")
        from datasets import load_from_disk
        return load_from_disk(cache_path), tokenizer

    print("[DATA] Loading raw dataset...")
    dataset = load_dataset(DATASET_NAME, DATASET_SUBSET)
    
    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=SEQ_LEN,
            padding="max_length",
            return_special_tokens_mask=True,
        )

    print("[DATA] Tokenizing dataset...")
    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    tokenized.save_to_disk(cache_path)
    
    train_tokens = sum(len(x) for x in tokenized["train"]["input_ids"])
    print(f"[DATA] Total training tokens: {train_tokens:,}")
    return tokenized, tokenizer

def get_dataloader(tokenized_dataset, split="train", batch_size=256, seed=42):
    """Return a simple PyTorch dataloader for the tokenized dataset."""
    from torch.utils.data import DataLoader
    
    # We only need input_ids
    class TokenDataset(torch.utils.data.Dataset):
        def __init__(self, hf_ds):
            self.input_ids = hf_ds["input_ids"]
        def __len__(self):
            return len(self.input_ids)
        def __getitem__(self, idx):
            return torch.tensor(self.input_ids[idx], dtype=torch.long)
            
    ds = TokenDataset(tokenized_dataset[split])
    
    # Do not shuffle test subset if split == 'validation' or 'test'
    shuffle = split == 'train'
    
    # Strict dataloader determinism
    g = torch.Generator()
    g.manual_seed(seed)
    
    return DataLoader(
        ds, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=0,      # No async worker threading noise
        generator=g
    )

if __name__ == "__main__":
    prepare_data()
