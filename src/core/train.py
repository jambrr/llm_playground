import torch
from dataclasses import dataclass, asdict
from .data import get_batch

@dataclass
class TrainConfig:
    batch_size: int = 64
    learning_rate: float = 3e-4
    max_iters: int = 1000
    eval_interval: int = 300
    eval_iters: int = 200
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

@torch.no_grad()
def estimate_loss(model, train_data, val_data, config):
    """Average the loss over several batches for each split."""
    out = {}
    model.eval()

    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            x, y = get_batch(data, model.config.block_size, config)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()

    model.train()
    return out

def train(model, train_data, val_data, config):
    """Train model on train_data, printing train/val loss every eval_interval steps."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    for step in range(config.max_iters):
        # Every once in a while, evaluate the loss on the train and val sets
        if step % config.eval_interval == 0 or step == config.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, config)
            print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        xb, yb = get_batch(train_data, model.config.block_size, config)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return model

def save_checkpoint(model, path):
    """Save the weights together with the config needed to rebuild the model."""
    print(f"Saving the weight at: {path}")
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, path)
