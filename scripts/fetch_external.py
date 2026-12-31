"""Fetch the author-hosted DsPCBSD+ archive and verify before safe extraction."""

import hashlib
import json
import zipfile
from pathlib import Path

import requests


def main():
    root = Path("data/external/dspcbsd")
    root.mkdir(parents=True, exist_ok=True)
    metadata = requests.get("https://api.figshare.com/v2/articles/24970329", timeout=60)
    metadata.raise_for_status()
    source = metadata.json()
    item = next(f for f in source["files"] if f["id"] == 44069552)
    archive = root / "DsPCBSD.zip"
    if not archive.exists():
        with requests.get(item["download_url"], stream=True, timeout=120) as response:
            response.raise_for_status()
            with archive.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()  # Author's published integrity checksum.
    if archive.stat().st_size != 128541608 or digest != "508334b65bdaea7336f4c1b5d5a80a81":
        raise ValueError("Archive differs from the frozen author source")
    (root / "source-metadata.json").write_text(json.dumps(source, indent=2))
    destination = (root / "raw").resolve()
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            if not (destination / member.filename).resolve().is_relative_to(destination):
                raise ValueError("Unsafe archive path")
        package.extractall(destination)
    print("Author archive verified and extracted; downloaded Python files are not executed.")


if __name__ == "__main__":
    main()
