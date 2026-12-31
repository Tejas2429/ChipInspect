"""Fetch a small author-labeled VisA normal-PCB subset using bounded HTTP ranges."""

import argparse
import csv
import hashlib
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from core.images import decode_image

URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
CSV_URL = "https://raw.githubusercontent.com/amazon-science/spot-diff/main/split_csv/1cls.csv"


def header(block):
    if len(block) != 512:
        return None
    try:
        checksum = int(block[148:156].strip(b"\x00 ") or b"0", 8)
        if checksum != sum(block[:148]) + 256 + sum(block[156:]):
            return None
        name = block[:100].split(b"\x00")[0].decode("utf-8").removeprefix("./")
        size = int(block[124:136].strip(b"\x00 ") or b"0", 8)
        return name, size, block[156:157]
    except (ValueError, UnicodeError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/external/visa_clean"))
    parser.add_argument("--previous-manifest", type=Path)
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=["pcb1", "pcb2", "pcb3", "pcb4"],
        default=["pcb1", "pcb2", "pcb3", "pcb4"],
    )
    parser.add_argument("--per-category", type=int, default=50)
    args = parser.parse_args()
    if not 1 <= args.per_category <= 200:
        raise ValueError("Subset size must be between 1 and 200 per category")
    root = args.output
    previous = json.loads(args.previous_manifest.read_text()) if args.previous_manifest else None
    if (root / "manifest.json").exists():
        raise RuntimeError("Do not overwrite frozen clean evaluation data")
    root.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    retries = Retry(
        total=4,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    response = session.get(CSV_URL, timeout=60)
    response.raise_for_status()
    (root / "author-split.csv").write_bytes(response.content)
    author = {r["image"]: r for r in csv.DictReader(io.StringIO(response.text)) if r.get("image")}
    source = session.head(URL, timeout=60)
    source.raise_for_status()
    total, etag = int(source.headers["Content-Length"]), source.headers["ETag"]
    previous_rows = [r for rows in previous["splits"].values() for r in rows] if previous else []
    if previous and (etag != previous["source_etag"] or total != previous["source_size"]):
        raise ValueError("Archive identity changed since the previous evaluation")
    downloaded = 0
    local = threading.local()
    counter_lock = threading.Lock()

    def get(start, count):
        nonlocal downloaded
        end = min(total - 1, start + count - 1)
        if not hasattr(local, "session"):
            local.session = requests.Session()
            local.session.mount("https://", HTTPAdapter(max_retries=retries))
        with local.session.get(
            URL, headers={"Range": f"bytes={start}-{end}", "If-Match": etag}, stream=True, timeout=60
        ) as result:
            if (
                result.status_code != 206
                or result.headers.get("Content-Range") != f"bytes {start}-{end}/{total}"
            ):
                raise RuntimeError("Server must honor bounded ranges and frozen archive identity")
            content = result.raw.read(end - start + 2)
            if len(content) != end - start + 1:
                raise ValueError("Truncated or oversized range")
            with counter_lock:
                downloaded += len(content)
            return content

    anchors = {}

    def probe_headers(probe):
        start = (total * probe // 49) // 512 * 512
        content = get(start, 512 * 1024)
        found = []
        for offset in range(0, len(content) - 511, 512):
            item = header(content[offset : offset + 512])
            if not item:
                continue
            name, size, kind = item
            category = name.split("/")[0]
            if (
                category in {"pcb1", "pcb2", "pcb3", "pcb4"}
                and name in author
                and author[name]["label"] == "normal"
                and kind in {b"0", b"\x00"}
            ):
                found.append((category, start + offset))
        return found

    if previous:
        for category in args.categories:
            anchors[category] = max(
                r["archive_header_offset"] for r in previous_rows if r["category"] == category
            )
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for found in pool.map(probe_headers, range(49)):
                for category, offset in found:
                    if category in args.categories:
                        anchors.setdefault(category, offset)
    print(f"Located categories: {sorted(anchors)}", flush=True)
    if set(anchors) != set(args.categories):
        raise RuntimeError(f"Could not locate all PCB categories with bounded probes: {anchors}")
    rows, seen = [], {r["id"] for r in previous_rows}
    old_hashes = {r["sha256"] for r in previous_rows}
    cached_blocks = {}

    def read(start, count):
        result = bytearray()
        while count:
            block_size = 4 * 1024 * 1024
            base = start // block_size * block_size
            if base not in cached_blocks:
                if len(cached_blocks) >= 3:
                    cached_blocks.pop(next(iter(cached_blocks)))
                cached_blocks[base] = get(base, min(block_size, total - base))
            chunk = cached_blocks[base]
            offset = start - base
            size = min(count, len(chunk) - offset)
            if size <= 0:
                raise ValueError("Range read beyond archive")
            result.extend(chunk[offset : offset + size])
            start += size
            count -= size
        return bytes(result)

    for category, anchor in sorted(anchors.items()):
        position, found, examined = anchor, 0, 0
        while found < args.per_category and examined < 1000:
            block = read(position, 512)
            item = header(block)
            if not item:
                raise ValueError("Invalid tar header/checksum")
            name, size, kind = item
            examined += 1
            if (
                name in author
                and author[name]["label"] == "normal"
                and name.startswith(category + "/")
                and name not in seen
            ):
                if size > 8 * 1024 * 1024:
                    raise ValueError("Unexpected image size")
                data = read(position + 512, size)
                image = decode_image(data)
                digest = hashlib.sha256(data).hexdigest()
                if digest in old_hashes:
                    raise ValueError("New clean cohort duplicates a previously evaluated image")
                path = root / f"{category}-{found:03d}.jpg"
                path.write_bytes(data)
                rows.append(
                    {
                        "id": name,
                        "path": str(path.resolve()),
                        "sha256": digest,
                        "width": image.shape[1],
                        "height": image.shape[0],
                        "truth": [],
                        "kind": "verified_clean",
                        "is_clean": True,
                        "label_source": "VisA author normal label",
                        "category": category,
                        "split": "val" if category in {"pcb1", "pcb2"} else "test",
                        "archive_header_offset": position,
                    }
                )
                seen.add(name)
                found += 1
            position += 512 + ((size + 511) // 512) * 512
        if found != args.per_category:
            raise RuntimeError(f"Normal subset incomplete for {category}: {found}")
        print(f"{category}: {found} normal images", flush=True)
    assert len({r["sha256"] for r in rows}) == len(rows)
    manifest = {
        "dataset": "VisA",
        "source_url": URL,
        "source_etag": etag,
        "source_size": total,
        "license": "CC BY 4.0",
        "attribution": "Zou et al., SPot-the-Difference, ECCV 2022; amazon-science/spot-diff",
        "author_csv_url": CSV_URL,
        "author_csv_sha256": hashlib.sha256(response.content).hexdigest(),
        "downloaded_bytes": downloaded,
        "policy": "Author-labeled visually normal PCB images; external clean-domain check, not electrical certification or target-camera clean-board FPR. PCB1/2 development only, PCB3/4 sealed final. No training on these images.",
        "previous_manifest_sha256": hashlib.sha256(args.previous_manifest.read_bytes()).hexdigest()
        if previous
        else None,
        "splits": {key: [r for r in rows if r["split"] == key] for key in ["val", "test"]},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"images": len(rows), "downloaded_mb": downloaded / 1024**2}), flush=True)


if __name__ == "__main__":
    main()
