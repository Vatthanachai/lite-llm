"""Download selected public-domain literary works from NLTK's Gutenberg corpus."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen


SOURCE = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
ARCHIVE_SHA256 = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
WORKS = (
    "austen-emma.txt", "austen-persuasion.txt", "austen-sense.txt", "blake-poems.txt",
    "carroll-alice.txt", "edgeworth-parents.txt", "melville-moby_dick.txt", "milton-paradise.txt",
    "shakespeare-caesar.txt", "shakespeare-hamlet.txt", "shakespeare-macbeth.txt", "whitman-leaves.txt",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError(f"output already exists: {args.output}")
    with urlopen(SOURCE, timeout=60) as response:
        archive_data = response.read(10_000_001)
    if len(archive_data) > 10_000_000 or hashlib.sha256(archive_data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("source archive hash does not match the recorded version")
    rows = []
    with zipfile.ZipFile(io.BytesIO(archive_data)) as archive:
        for name in WORKS:
            content = archive.read(f"gutenberg/{name}").decode("latin-1")
            rows.append({
                "text": content,
                "source": f"{SOURCE}#gutenberg/{name}",
                "revision": f"sha256:{ARCHIVE_SHA256}",
                "license": "Public domain literary work; verify edition and jurisdiction before redistribution",
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
