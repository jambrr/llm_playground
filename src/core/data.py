import torch

def load_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()

def load_data(text, tokenizer, train_split=0.9):
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    n = int(train_split * len(data))
    return data[:n], data[n:]

def get_batch(data, block_size, config):
    """Sample a random batch of input/target sequences from data."""
    ix = torch.randint(len(data) - block_size, (config.batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    # Targets are the inputs shifted one token to the right
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(config.device), y.to(config.device)
