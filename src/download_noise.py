"""Phase 1.3 — public background noise for the `noise` class (ESC-50, non-animal only).

Usage (from birdcount/):
    python -m src.download_noise

Puts WAVs in data/raw/noise/esc50/<category>/ and writes data/raw/noise/metadata.csv.
Your own campus recordings go in data/raw/noise/campus/ (any audio format).
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from src import utils


def fetch(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)
    return dest


def main() -> None:
    cfg = utils.load_config()
    noise_root = utils.path(cfg, "raw_noise")
    out_root = noise_root / "esc50"
    (noise_root / "campus").mkdir(parents=True, exist_ok=True)

    zip_path = fetch(cfg["esc50"]["url"], utils.ROOT / "data" / "raw" / "_downloads" / "ESC-50-master.zip")
    keep = set(cfg["esc50"]["categories"])

    with zipfile.ZipFile(zip_path) as z:
        meta_name = next(n for n in z.namelist() if n.endswith("meta/esc50.csv"))
        meta = pd.read_csv(z.open(meta_name))
        meta = meta[meta["category"].isin(keep)].copy()
        prefix = meta_name.rsplit("meta/", 1)[0] + "audio/"
        rows = []
        for _, m in tqdm(meta.iterrows(), total=len(meta), desc="extract"):
            dest = out_root / m["category"] / m["filename"]
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(prefix + m["filename"]))
            rows.append({"file": dest.relative_to(utils.ROOT).as_posix(), "source": "esc50",
                         "category": m["category"], "fold": m["fold"],
                         "recording_id": f"esc50_{m['src_file']}",  # same source clip -> same group
                         "length_s": 5.0, "lic": "CC BY-NC 3.0"})

    df = pd.DataFrame(rows)
    df.to_csv(noise_root / "metadata.csv", index=False)
    missing = keep - set(df["category"])
    print(f"ESC-50 noise: {len(df)} clips, {df['length_s'].sum() / 60:.1f} min, "
          f"{df['category'].nunique()} categories")
    if missing:
        print("  categories not found in ESC-50:", sorted(missing))


if __name__ == "__main__":
    main()
