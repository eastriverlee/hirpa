"""Download real-data corpora from HuggingFace raw URLs and emit per-language text files.

One-time bootstrap. Populates `data/real/{lang}.txt` with documents the HIRPA
training loop consumes via `src/data/text_corpus_loader.mojo`. The Mojo side
expects one document per line, UTF-8, comment lines prefixed with `#`.

Design choices:
- **stdlib only** (`urllib.request`, `gzip`, `json`). The pixi environment's
  `fsspec` pin conflicts with every published `datasets` release, so the HF
  Python SDK isn't available here. Raw HTTP fetch against HuggingFace's
  CDN works fine for the small samples we need at bootstrap time.
- **Streaming, bounded reads**. We fetch only the first N lines / bytes via
  range-limited reads so the script works on large corpora without
  downloading the full file.
- **Per-language file**. Matches how the Mojo loader is invoked.
- **Deterministic ordering**. Documents arrive in dataset order.

Default source (Oct 2025):
- English: `roneneldan/TinyStories` — public-domain children's stories used
  as the M5 Phase 0 sanity corpus per architecture.md §9.2. The repo ships
  the training set as a plain text file at a predictable HF Hub URL.

Extending:
- Wikipedia dumps (`wikimedia/wikipedia`) come as Parquet; for bulk
  multilingual seed data point a subsequent loader at the `.parquet` URLs.
- OSCAR subsets, mC4, HPLT all provide direct raw-text or JSONL URLs.

Licenses are the caller's responsibility; HIRPA does not redistribute.

Usage:
    pixi run python scripts/download_real_corpora.py \\
        --output-dir data/real \\
        --max-docs-per-language 1000
"""

from __future__ import annotations

import argparse
import gzip
import io
import os
import urllib.request
from typing import Iterable, Iterator


TINY_STORIES_VALID_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories"
    "/resolve/main/TinyStoriesV2-GPT4-valid.txt"
)

TINY_STORIES_TRAIN_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories"
    "/resolve/main/TinyStoriesV2-GPT4-train.txt"
)


def stream_lines_from_url(url: str, max_bytes: int) -> Iterator[str]:
    request = urllib.request.Request(
        url,
        headers={"Range": f"bytes=0-{max_bytes - 1}"},
    )
    with urllib.request.urlopen(request) as response:
        encoding = response.headers.get("Content-Encoding", "")
        stream: io.IOBase
        if encoding == "gzip":
            stream = gzip.GzipFile(fileobj=response)
        else:
            stream = response
        for raw_bytes in stream:
            try:
                yield raw_bytes.decode("utf-8", errors="ignore")
            except Exception:
                continue


def document_boundary_parse(
    raw_lines: Iterable[str],
    document_separator: str,
) -> Iterator[str]:
    current_document_lines: list[str] = []
    for raw_line in raw_lines:
        stripped = raw_line.rstrip("\n").rstrip("\r")
        if stripped == document_separator:
            if current_document_lines:
                yield " ".join(current_document_lines).strip()
                current_document_lines = []
        else:
            current_document_lines.append(stripped)
    if current_document_lines:
        yield " ".join(current_document_lines).strip()


def write_documents(
    documents: Iterable[str],
    output_path: str,
    max_documents: int,
    source_url: str,
) -> int:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    written_count = 0
    with open(output_path, "w", encoding="utf-8") as file_handle:
        file_handle.write(
            f"# Downloaded by scripts/download_real_corpora.py from {source_url}\n"
        )
        for document in documents:
            if not document:
                continue
            if written_count >= max_documents:
                break
            file_handle.write(document.replace("\n", " ").replace("\r", " "))
            file_handle.write("\n")
            written_count += 1
    return written_count


def download_tinystories_english(
    output_path: str,
    max_documents: int,
    max_bytes: int,
    use_train_split: bool,
) -> int:
    source_url = (
        TINY_STORIES_TRAIN_URL if use_train_split else TINY_STORIES_VALID_URL
    )
    raw_lines = stream_lines_from_url(source_url, max_bytes)
    documents = document_boundary_parse(raw_lines, document_separator="<|endoftext|>")
    return write_documents(documents, output_path, max_documents, source_url)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/real")
    parser.add_argument("--max-docs-per-language", type=int, default=500)
    parser.add_argument(
        "--max-bytes", type=int, default=4 * 1024 * 1024,
        help="cap on bytes fetched from the CDN per language source",
    )
    parser.add_argument(
        "--use-train-split", action="store_true",
        help="fetch the ~2GB training split instead of the ~20MB validation split",
    )
    args = parser.parse_args()

    english_path = os.path.join(args.output_dir, "en.txt")
    written = download_tinystories_english(
        english_path,
        args.max_docs_per_language,
        args.max_bytes,
        args.use_train_split,
    )
    print(f"[en] wrote {written} docs → {english_path}")


if __name__ == "__main__":
    main()
