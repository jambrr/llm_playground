from pathlib import Path
import json

class BPE:
    """Byte-level Byte Pair Encoding (BPE) tokenizer.

    Text starts out as raw UTF-8 bytes (token ids 0-255). Training repeatedly
    merges the most frequent adjacent pair of tokens into a new token, which
    gets the next free id (256, 257, ...).
    """

    def __init__(self):
        self.ids = []     # training text as token ids, after merging
        self.merges = {}  # (id, id) -> new id, in the order they were learned
        self.vocab = {}   # id -> the bytes that token stands for

    @property
    def vocab_size(self):
        return len(self.vocab)

    def stats(self, ids):
        """Count how often each adjacent pair of ids occurs."""
        count = {}

        for i in range(len(ids) - 1):
            try:
                pair = ids[i], ids[i+1]
                count[pair] = count.get(pair, 0) + 1

            except Exception as e:
                print("Error: ", e)

        return count

    def init_merges(self, ids, pair, idx):
        """Return a copy of ids with every occurrence of pair replaced by idx."""
        i = 0
        new_ids = []

        while i < len(ids):
            x, y = pair
            # The bounds check keeps ids[i+1] valid on the last element
            if i < (len(ids) - 1) and x == ids[i] and y == ids[i+1]:
                new_ids.append(idx)
                i += 2  # skip both halves of the merged pair
            else:
                new_ids.append(ids[i])
                i += 1

        return new_ids

    def train(self, train_data_path, vocab_size, output_dir, save=True):
        """Learn merges from a text file until the vocab has vocab_size tokens.

        Writes vocab.json and merges.json to output_dir if save is True.
        Returns the merged training ids and the learned merges.
        """
        with open(train_data_path) as f:
            text = f.read()

        byte_array = bytearray(text, "utf-8")
        self.ids = list(byte_array)
        # The 256 single-byte tokens already exist, the rest come from merges
        num_merges = vocab_size - 256

        for i in range(num_merges):
            stats = self.stats(self.ids)
            # Stop early if the text has no pairs left to merge
            if not stats:
                break
            top_pair = max(stats, key=stats.get)
            idx = 256 + i
            self.ids = self.init_merges(self.ids, top_pair, idx)
            self.merges[top_pair] = idx

        self.build_vocab()

        if save:
            self.save_vocab_and_merges(output_dir)

        return self.ids, self.merges

    def encode(self, text):
        """Convert text to a list of token ids using the learned merges."""
        tokens = list(text.encode("utf-8"))

        while len(tokens) >= 2:
            stats = self.stats(tokens)
            # Apply the earliest learned merge first, since later merges can
            # build on it. Pairs that were never merged rank as infinity.
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            # If even the best pair is unknown, nothing is left to merge
            if pair not in self.merges:
                break

            idx = self.merges[pair]
            tokens = self.init_merges(tokens, pair, idx)

        return tokens

    def decode(self, ids):
        """Convert a list of token ids back to text."""
        tokens = b"".join(self.vocab[idx] for idx in ids)
        # A token can end in the middle of a multi-byte character, so invalid
        # byte sequences become U+FFFD instead of raising an error
        text = tokens.decode("utf-8", errors="replace")
        return text

    def build_vocab(self):
        """Build the id -> bytes vocab from the merges."""
        # Start from the single bytes. Merges are in learned order, so both
        # halves of a pair are always in the vocab before it is needed.
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        for (x, y), m in self.merges.items():
            self.vocab[m] = self.vocab[x] + self.vocab[y]

    def save_vocab_and_merges(self, output_dir):
        """Write vocab.json and merges.json to output_dir.

        merges.json is all that's needed to load the tokenizer again.
        vocab.json is only for reading, to see what each token stands for.
        """
        # Some tokens are partial UTF-8 characters (e.g. the single byte 0xC3),
        # which show up as U+FFFD here. That's fine since this file is never loaded.
        serializable = {
            str(k): v.decode("utf-8", errors="replace") for k, v in self.vocab.items()
        }

        # Store the vocab (human-readable only)
        with open(Path(output_dir) / "vocab.json", "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)

        # Store the merges as a list, since JSON keys can't be tuples
        with open(Path(output_dir) / "merges.json", "w", encoding="utf-8") as f:
            merges_list = [
                {"pair": list(pair), "new_id": new_id} for pair, new_id in self.merges.items()
            ]
            json.dump(merges_list, f, ensure_ascii=False, indent=2)

    def load_merges(self, merges_path):
        """Load a trained tokenizer from its merges.json file."""
        # Load the merges (pairs are stored as lists, but dict keys must be tuples)
        with open(merges_path, "r", encoding="utf-8") as f:
            content = json.load(f)
            self.merges = {tuple(i['pair']): i['new_id'] for i in content}

        # The vocab follows from the merges, so rebuild it instead of loading it
        self.build_vocab()

    def get_merges(self):
        return self.merges

    def get_vocab(self):
        return self.vocab
