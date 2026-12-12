"""Verify a checkout of the shortlist, without loading any PyTorch objects."""
import csv
import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    with (root / "selected.tsv").open(encoding="utf-8") as stream:
        entries = list(csv.DictReader(stream, delimiter="\t"))
    files = {(root.parent / row["file"]).resolve() for row in entries}
    if len(files) != len(entries) or files != set(root.rglob("*.pt")):
        raise SystemExit("Missing, duplicated or unexpected checkpoint files")
    for row in entries:
        path = root.parent / row["file"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
        if digest.hexdigest() != row["sha256"]:
            raise SystemExit(f"Checksum mismatch for {path}")
    print(f"Verified {len(entries)} checkpoints")


if __name__ == "__main__":
    main()
