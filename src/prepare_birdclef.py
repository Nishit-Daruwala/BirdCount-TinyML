"""Phase 1.2 — top up target species from BirdCLEF (only recordings we don't already have).

Usage (from birdcount/):
    python -m src.prepare_birdclef --dry-run     # show what would be added
    python -m src.prepare_birdclef

Rules:
  * match BirdCLEF species to our classes by scientific name
  * rating >= min_rating (same bar as Xeno-canto A/B), type song or call
  * DEDUPLICATE by Xeno-canto ID against everything already downloaded
    (BirdCLEF audio comes from Xeno-canto; a duplicate could leak train -> test)
  * fill each class only up to max_total_per_species (XC + BirdCLEF)
  * India recordings first, then highest rating; skip files > max_length_sec
"""
from __future__ import annotations

import argparse
import ast
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import soundfile as sf
from tqdm import tqdm

from src import utils
from src.download_xc import META_COLS, save_metadata

INDIA_BBOX = (6.0, 37.5, 68.0, 97.5)  # lat_min, lat_max, lon_min, lon_max


def kaggle_api():
    utils.get_secret("KAGGLE_API_TOKEN")
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def fetch_file(api, competition: str, remote: str, dest: Path) -> Path:
    """Download one competition file to dest (handles Kaggle's optional .zip wrapping)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        api.competition_download_file(competition, remote, path=tmp, quiet=True)
        # the client may recreate sub-folders and/or wrap the file in a .zip
        files = [p for p in Path(tmp).rglob("*") if p.is_file()]
        for z in [p for p in files if p.suffix == ".zip"]:
            with zipfile.ZipFile(z) as zf:
                zf.extractall(Path(tmp) / "_unzipped")
        files = [p for p in Path(tmp).rglob("*") if p.is_file() and p.suffix != ".zip"]
        if len(files) != 1:
            raise RuntimeError(f"expected 1 file for {remote}, got {[f.name for f in files]}")
        shutil.move(str(files[0]), dest)
    return dest


def load_metadata(api, competition: str) -> pd.DataFrame:
    d = utils.ROOT / "data" / "raw" / "_downloads" / competition
    csv = d / "train_metadata.csv"
    if not csv.exists():
        fetch_file(api, competition, "train_metadata.csv", csv)
    return pd.read_csv(csv)


def existing_xc_ids(cfg: dict) -> set[int]:
    ids: set[int] = set()
    for key in ("raw_xc", "raw_unknown"):
        meta = utils.path(cfg, key) / "metadata.csv"
        if meta.exists():
            ids |= set(pd.read_csv(meta)["id"].astype(int))
    return ids


def xc_counts_on_disk(cfg: dict) -> dict[str, int]:
    meta = pd.read_csv(utils.path(cfg, "raw_xc") / "metadata.csv")
    meta = meta[meta["file"].map(lambda f: (utils.ROOT / f).exists())]
    return meta["class"].value_counts().to_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = utils.load_config()
    bc = cfg["birdclef"]
    comp = bc["competition"]
    api = kaggle_api()
    m = load_metadata(api, comp)

    sci_to_code = {s["scientific"]: s["code"] for s in cfg["species"]}
    ebird_to_sci = dict(zip(m["primary_label"], m["scientific_name"]))
    wanted_types = {t.lower() for t in cfg["xeno_canto"]["types"]}

    m = m[m["scientific_name"].isin(sci_to_code)].copy()
    m["class"] = m["scientific_name"].map(sci_to_code)
    m["xc_id"] = m["url"].astype(str).str.extract(r"xeno-canto\.org/(\d+)")[0].astype("Int64")
    m["types"] = m["type"].map(lambda s: {t.strip().lower() for t in ast.literal_eval(s)})
    m["also"] = m["secondary_labels"].map(
        lambda s: ";".join(ebird_to_sci.get(c, c) for c in ast.literal_eval(s)))
    lat_lo, lat_hi, lon_lo, lon_hi = INDIA_BBOX
    m["india"] = m["latitude"].between(lat_lo, lat_hi) & m["longitude"].between(lon_lo, lon_hi)

    have = existing_xc_ids(cfg)
    stats = []
    for code in sci_to_code.values():
        g = m[m["class"] == code]
        n_all = len(g)
        g = g[g["xc_id"].notna()]
        n_dup = int(g["xc_id"].isin(have).sum())
        g = g[~g["xc_id"].isin(have)]
        g = g[g["rating"] >= bc["min_rating"]]
        g = g[g["types"].map(lambda t: bool(t & wanted_types))]
        g = g.drop_duplicates("xc_id")
        stats.append((code, n_all, n_dup, g.sort_values(["india", "rating"], ascending=False)))

    on_disk = xc_counts_on_disk(cfg)
    cap = bc["max_total_per_species"]
    print(f"{'class':8s} {'birdclef':>8s} {'dup_xc':>7s} {'new_ok':>7s} {'have_xc':>8s} {'budget':>7s}")
    plan = []
    for code, n_all, n_dup, cands in stats:
        budget = max(0, cap - on_disk.get(code, 0))
        print(f"{code:8s} {n_all:8d} {n_dup:7d} {len(cands):7d} {on_disk.get(code, 0):8d} {budget:7d}")
        plan.append((code, cands, budget))
    if args.dry_run:
        return

    out_root = utils.path(cfg, "raw_birdclef")
    meta_path = out_root / "metadata.csv"
    max_len = cfg["xeno_canto"]["max_length_sec"]
    for code, cands, budget in plan:
        if budget == 0:
            continue
        rows = []
        bar = tqdm(total=min(budget, len(cands)), desc=f"  {code}", unit="rec")
        for _, r in cands.iterrows():
            if len(rows) >= budget:
                break
            dest = out_root / code / f"XC{int(r['xc_id'])}.ogg"
            try:
                if not dest.exists():
                    fetch_file(api, comp, f"train_audio/{r['filename']}", dest)
                dur = sf.info(str(dest)).duration
                if dur > max_len:
                    dest.unlink()
                    continue
            except Exception as e:
                print(f"    ! {r['filename']} failed: {e}")
                continue
            gen, sp = r["scientific_name"].split()[:2]
            rows.append({
                "id": int(r["xc_id"]), "class": code, "gen": gen, "sp": sp,
                "en": r["common_name"], "type": ", ".join(sorted(r["types"])), "q": r["rating"],
                "length_s": round(dur, 2), "country": "India" if r["india"] else None,
                "loc": None, "lat": r["latitude"], "lon": r["longitude"], "rec": r["author"],
                "lic": r["license"], "url": r["url"], "also": r["also"],
                "file": dest.relative_to(utils.ROOT).as_posix(),
            })
            bar.update(1)
        bar.close()
        save_metadata(rows, meta_path)
        print(f"  {code}: added {len(rows)}")


if __name__ == "__main__":
    main()
