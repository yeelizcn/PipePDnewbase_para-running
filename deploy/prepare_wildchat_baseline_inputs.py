"""Stream WildChat and tokenize on CPU only; never loads model weights."""
import argparse
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", default="a09a35458c702b33eeacc393d103063234e8bc28")
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-length", type=int, default=3)
    parser.add_argument("--max-rows", type=int, default=2000)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    dataset_id = "allenai/WildChat-1M"
    revision = HfApi().dataset_info(dataset_id).sha
    stream = load_dataset(dataset_id, split="train", revision=revision, streaming=True)
    lengths = (512, 800, 1024, 1200, 1600, 2000, 2500, 3000)
    buckets = {n: [] for n in lengths}
    scanned = 0
    iterator = iter(stream)
    for index, item in enumerate(iterator):
        scanned += 1
        # First user turn only: these are independent prefill requests.
        history = []
        for message in item.get("conversation", []):
            role = message.get("role")
            if role not in {"system", "user"}:
                break
            history.append(dict(role=role, content=message["content"]))
            if role == "user":
                ids = tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=True)
                for n in lengths:
                    if len(ids) >= n and len(buckets[n]) < args.per_length:
                        buckets[n].append(dict(
                            kind="prefill", token_ids=ids[:n], history_tokens=0,
                            source=dict(dataset=dataset_id, revision=revision, row_index=index,
                                        conversation_hash=str(item.get("conversation_hash", "")),
                                        original_tokens=len(ids), prefix_truncated=len(ids) > n)))
                break
        if all(len(rows) >= args.per_length for rows in buckets.values()) or scanned >= args.max_rows:
            break
    # Close the parquet stream before interpreter shutdown (PyArrow prefetch).
    iterator.close()
    missing = {n: len(rows) for n, rows in buckets.items() if len(rows) < args.per_length}
    if missing:
        raise RuntimeError(f"Insufficient real samples after {scanned} rows: {missing}; no synthetic fallback")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row) + "\n" for rows in buckets.values() for row in rows), encoding="utf-8")
    print(json.dumps(dict(samples=sum(map(len, buckets.values())), scanned=scanned, revision=revision)))


if __name__ == "__main__":
    main()
