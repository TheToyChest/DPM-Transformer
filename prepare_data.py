import argparse
import os
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm


def write_split(dataset_iter, filepath: str, target_tokens: int, enc, chunk_size: int = 1_000_000):
    """Streams documents, tokenizes with GPT-2 BPE, and writes uint16 tokens to disk."""
    eot = enc.eot_token
    buffer = []
    written = 0

    with open(filepath, "wb") as f, tqdm(
        total=target_tokens, unit="tok", unit_scale=True, desc=os.path.basename(filepath)
    ) as pbar:
        for example in dataset_iter:
            text = example.get("text", "")
            if not text:
                continue

            tokens = enc.encode_ordinary(text)
            tokens.append(eot)
            buffer.extend(tokens)

            while len(buffer) >= chunk_size and written < target_tokens:
                take = min(chunk_size, target_tokens - written)
                np.asarray(buffer[:take], dtype=np.uint16).tofile(f)
                del buffer[:take]
                written += take
                pbar.update(take)

            if written >= target_tokens:
                break

        # Flush any remaining tokens if the stream ended early
        if buffer and written < target_tokens:
            take = min(len(buffer), target_tokens - written)
            np.asarray(buffer[:take], dtype=np.uint16).tofile(f)
            written += take
            pbar.update(take)

    print(f"[DATA] Wrote {written:,} tokens ({written / 1e6:.2f}M) to {filepath}")


def parse_args():
    p = argparse.ArgumentParser(description="Build GPT-2 tokenized OpenWebText train/val .bin files.")
    p.add_argument("--out_dir", type=str, default="./data")
    p.add_argument("--dataset", type=str, default="Skylion007/openwebtext")
    p.add_argument("--train_tokens", type=int, default=1_050_000_000, help="Number of training tokens (default: 1.05B).")
    p.add_argument("--val_tokens", type=int, default=20_000_000, help="Number of validation tokens (default: 20M).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset(args.dataset, split="train", streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=10_000)
    ds_iter = iter(ds)

    val_path = os.path.join(args.out_dir, "owt_val.bin")
    train_path = os.path.join(args.out_dir, "owt_train.bin")

    # Pull validation first, then training from the same shuffled stream (zero overlap)
    write_split(ds_iter, val_path, args.val_tokens, enc)
    write_split(ds_iter, train_path, args.train_tokens, enc)


if __name__ == "__main__":
    main()