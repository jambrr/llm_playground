from pathlib import Path

from core.tokenizers import BPE

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
print(Path(__file__).parent)

if __name__ == "__main__":
    tokenizer = BPE()
    tokenizer.train(
        train_data_path=DATA_DIR / "input.txt",
        vocab_size=276,
        output_dir=DATA_DIR
    )
    tokenizer.load_merges(
        merges_path=DATA_DIR / "merges.json"
    )

    enc = tokenizer.encode("Hello café")
    dec = tokenizer.decode(enc)

    print(f"Encoded text: {enc}")
    print(f"Decoded text: {dec}")