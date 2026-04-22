"""Download a public-domain English dictionary as JSON.

Uses Webster's 1913 from the matthewreagan/WebstersEnglishDictionary
repository — public-domain, single compact JSON with ~85K entries in
`{word: definition}` form. No auth, no rate limits, small file.

Output: `data/real/webster_1913.json`

Usage:
    pixi run python scripts/download_dictionary.py
"""

from __future__ import annotations

import argparse
import os
import urllib.request


DICTIONARY_URL = (
    "https://raw.githubusercontent.com/"
    "matthewreagan/WebstersEnglishDictionary/"
    "master/dictionary_compact.json"
)


def download_dictionary(output_path: str) -> int:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with urllib.request.urlopen(DICTIONARY_URL) as response:
        payload = response.read()
    with open(output_path, "wb") as file_handle:
        file_handle.write(payload)
    return len(payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/real/webster_1913.json")
    arguments = parser.parse_args()
    size_bytes = download_dictionary(arguments.output)
    print(
        f"downloaded Webster's 1913: {size_bytes / 1_000_000:.2f} MB → "
        f"{arguments.output}"
    )


if __name__ == "__main__":
    main()
