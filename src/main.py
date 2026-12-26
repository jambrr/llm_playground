from pathlib import Path

from core.models import GPTLanguageModel, GPTConfig
from core.tokenizers import CharTokenizer, BPE
from core.data import load_data, load_text
from core.train import TrainConfig, train, save_checkpoint

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

if __name__ == "__main__":
    text = load_text(DATA_DIR / "input.txt")
    # ct = CharTokenizer(text=text)
    ct = BPE()
    ct.train(
        train_data_path=DATA_DIR / "input.txt",
        vocab_size=512,
        output_dir=DATA_DIR
    )
    print(f"vocab size: {ct.vocab_size}")
    train_data, val_data = load_data(text, ct)
    print(train_data.shape)
    print(val_data.shape)

    gpt_config = GPTConfig(
        vocab_size=ct.vocab_size,
        attention="mla"
    )
    train_config = TrainConfig()
    print(gpt_config.vocab_size)
    model = GPTLanguageModel(gpt_config).to(device="cuda")

    model = train(model, train_data, val_data, train_config)
    save_checkpoint(model, DATA_DIR / "new_model.pt")


# from core.tokenizers import BPE

# DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# print(Path(__file__).parent)

# if __name__ == "__main__":
#     tokenizer = BPE()
#     tokenizer.train(
#         train_data_path=DATA_DIR / "input.txt",
#         vocab_size=276,
#         output_dir=DATA_DIR
#     )
#     tokenizer.load_merges(
#         merges_path=DATA_DIR / "merges.json"
#     )

#     enc = tokenizer.encode("Hello café")
#     dec = tokenizer.decode(enc)

#     print(f"Encoded text: {enc}")
#     print(f"Decoded text: {dec}")