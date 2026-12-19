"""Downloads the 3D pose of the two Block P matches to `data/raw/pose/<match>/` and writes `MANIFEST_pose.json`.

NOTE: ~1.27 GB (623 408 231 + 644 327 811 bytes). The SHA-256 is computed on arrival and must match the one
published by Hugging Face (`lfs.oid` field); if it does not, the file is deleted and the script fails.
`--dry-run` only lists the published URLs, sizes and SHA-256 (it queries public metadata; it downloads nothing).
Usage: `PYTHONPATH=src:scripts .venv/bin/python scripts/download_pose.py [--dry-run] [--matches 1925299]`
"""
import argparse
import json
import urllib.request

from football_active_rest.config import Paths
from football_active_rest.pose import (
    BASE_URL,
    POSE_MATCHES,
    PUBLISHED,
    TREE_URL,
    ChecksumError,
    manifest_entry,
    manifest_path,
    pose_zip_path,
    stream_download,
    verify_sha256,
    write_pose_manifest,
)

_AGENT = {"User-Agent": "football-active-rest-pose-downloader"}


def url_of(match_id: int) -> str:
    return f"{BASE_URL}/{match_id}.jsonl.zip"


def published_now() -> dict[int, dict]:
    """Size and SHA-256 that Hugging Face publishes now (metadata only)."""
    request = urllib.request.Request(TREE_URL, headers=_AGENT)
    with urllib.request.urlopen(request, timeout=60) as response:
        listing = json.load(response)
    found = {}
    for item in listing:
        name = item["path"].rsplit("/", 1)[-1].removesuffix(".jsonl.zip")
        if name.isdigit():
            found[int(name)] = {"bytes": item["size"], "sha256": (item.get("lfs") or {}).get("oid")}
    return found


def dry_run(matches: list[int], paths: Paths) -> None:
    live = published_now()
    total = 0
    for mid in matches:
        now, expected = live.get(mid), PUBLISHED[mid]
        same = now == expected
        total += expected["bytes"]
        print(f"{mid}: {url_of(mid)}\n  -> {pose_zip_path(paths, mid)}\n  {expected['bytes']} bytes, SHA-256 {expected['sha256']}  (Hugging Face now: {'equal' if same else now})")
    print(f"Total: {total} bytes ({total / 1e9:.2f} GB). Manifest: {manifest_path(paths)}")


def download(matches: list[int], paths: Paths) -> None:
    manifest = manifest_path(paths)
    entries = json.loads(manifest.read_text(encoding="utf-8"))["files"] if manifest.exists() else {}
    for mid in matches:
        dest, expected = pose_zip_path(paths, mid), PUBLISHED[mid]
        if dest.exists():
            try:
                verify_sha256(dest, expected["sha256"])
                print(f"{mid}: already downloaded and verified")
            except ChecksumError:
                raise SystemExit(f"{dest} exists but its SHA-256 is wrong; remove it by hand and run again")
            info = {"sha256": expected["sha256"], "bytes": dest.stat().st_size}
        else:
            print(f"{mid}: downloading {expected['bytes']} bytes ...", flush=True)
            with urllib.request.urlopen(urllib.request.Request(url_of(mid), headers=_AGENT), timeout=120) as response:
                info = stream_download(response, dest, expected["sha256"], expected["bytes"])
            print(f"{mid}: SHA-256 {info['sha256']} (equal to the published one)")
        key, entry = manifest_entry(mid, info)
        entries[key] = entry
        write_pose_manifest(entries, paths)  # written after each match: a failure on the second does not lose the first


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="lists the published URLs, sizes and SHA-256; does not download")
    ap.add_argument("--matches", type=int, nargs="*", default=list(POSE_MATCHES), choices=list(POSE_MATCHES))
    args = ap.parse_args()
    (dry_run if args.dry_run else download)(args.matches, Paths())
