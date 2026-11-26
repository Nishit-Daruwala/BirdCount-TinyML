"""Phase 1.1 — download Xeno-canto recordings for target species and `unknown` species.

Usage (from birdcount/):
    python -m src.download_xc --dry-run            # just count what is available
    python -m src.download_xc                      # targets + unknown
    python -m src.download_xc --group targets --only houcro

Rules (from the implementation plan):
  * quality A/B only (q:">C"), type song or call, recordings <= max_length_sec
  * India recordings first, then topped up worldwide, capped per species
  * ~1 request per second, resumable (existing files are skipped)
  * metadata.csv keeps id, species, type, quality, length, country, lat, lon,
    recordist and licence for credits and for grouping splits later
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from src import utils

META_COLS = ["id", "class", "gen", "sp", "en", "type", "q", "length_s", "country",
             "loc", "lat", "lon", "rec", "lic", "url", "also", "file"]


def length_to_sec(s: str) -> float:
    parts = [float(p) for p in str(s).split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


class XenoCanto:
    def __init__(self, cfg: dict):
        self.xc = cfg["xeno_canto"]
        self.key = utils.get_secret("XC_API_KEY")
        self.delay = float(self.xc["request_delay_sec"])
        self.session = requests.Session()

    def _get(self, url: str, **kw) -> requests.Response:
        for attempt in range(4):
            try:
                r = self.session.get(url, timeout=kw.pop("timeout", 60), **kw)
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                return r
            except (requests.RequestException, requests.HTTPError):
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("unreachable")

    def query(self, query: str) -> list[dict]:
        recs, page = [], 1
        while True:
            r = self._get(self.xc["api_url"], params={"query": query, "key": self.key, "page": page})
            j = r.json()
            if "error" in j:
                raise RuntimeError(f"Xeno-canto error for {query!r}: {j}")
            recs.extend(j.get("recordings", []))
            time.sleep(self.delay)
            if page >= int(j.get("numPages", 1)):
                return recs
            page += 1

    def candidates(self, gen: str, sp: str) -> list[dict]:
        """India first, then the rest of the world; quality A before B."""
        base = f'gen:{gen} sp:{sp} q:">C" len:"<{int(self.xc["max_length_sec"])}"'
        country = self.xc.get("country")
        local = self.query(f'{base} cnt:"{country}"') if country else []
        world = self.query(base)
        wanted = {t.lower() for t in self.xc["types"]}

        def ok(rec):
            if not rec.get("file"):  # restricted species: audio hidden by Xeno-canto
                return False
            types = {t.strip().lower() for t in str(rec.get("type", "")).split(",")}
            return bool(types & wanted)

        seen, out = set(), []
        for group in (local, world):
            for rec in sorted(group, key=lambda r: r.get("q", "Z")):
                if rec["id"] in seen or not ok(rec):
                    continue
                seen.add(rec["id"])
                out.append(rec)
        return out

    def download(self, rec: dict, out_dir: Path) -> Path:
        ext = Path(rec.get("file-name") or "x.mp3").suffix.lower() or ".mp3"
        existing = list(out_dir.glob(f"XC{rec['id']}.*"))
        if existing:
            return existing[0]
        dest = out_dir / f"XC{rec['id']}{ext}"
        tmp = dest.with_suffix(dest.suffix + ".part")
        r = self._get(rec["file"], timeout=120)
        r.raise_for_status()
        tmp.write_bytes(r.content)
        tmp.replace(dest)  # atomic: a half-written file never looks complete
        time.sleep(self.delay)
        return dest


def to_row(rec: dict, cls: str, path: Path, root: Path) -> dict:
    return {
        "id": int(rec["id"]), "class": cls, "gen": rec.get("gen"), "sp": rec.get("sp"),
        "en": rec.get("en"), "type": rec.get("type"), "q": rec.get("q"),
        "length_s": length_to_sec(rec.get("length", "0")), "country": rec.get("cnt"),
        "loc": rec.get("loc"), "lat": rec.get("lat"), "lon": rec.get("lon"),
        "rec": rec.get("rec"), "lic": rec.get("lic"), "url": rec.get("url"),
        "also": ";".join(rec.get("also") or []),
        "file": path.relative_to(utils.ROOT).as_posix(),
    }


def save_metadata(rows: list[dict], meta_path: Path) -> None:
    new = pd.DataFrame(rows, columns=META_COLS)
    if meta_path.exists():
        old = pd.read_csv(meta_path)
        new = pd.concat([old, new]).drop_duplicates("id", keep="last")
    new.sort_values(["class", "id"]).to_csv(meta_path, index=False)


def run_species(xc: XenoCanto, gen: str, sp: str, cls: str, out_dir: Path,
                cap: int, meta_path: Path, dry_run: bool) -> tuple[int, int]:
    cands = xc.candidates(gen, sp)
    chosen = cands[:cap]
    n_local = sum(1 for r in chosen if r.get("cnt") == xc.xc.get("country"))
    label = f"{cls:8s} {gen} {sp}"
    print(f"{label:40s} available={len(cands):4d}  taking={len(chosen):4d}  (India {n_local})")
    if dry_run:
        return len(cands), len(chosen)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in tqdm(chosen, desc=f"  {cls}", leave=False, unit="rec"):
        try:
            path = xc.download(rec, out_dir)
            rows.append(to_row(rec, cls, path, utils.ROOT))
        except Exception as e:  # keep going; a rerun retries missing files
            print(f"    ! XC{rec['id']} failed: {e}")
    save_metadata(rows, meta_path)
    return len(cands), len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["targets", "unknown", "all"], default="all")
    ap.add_argument("--only", help="only this target class code / unknown 'Genus species'")
    ap.add_argument("--dry-run", action="store_true", help="count available recordings only")
    args = ap.parse_args()

    cfg = utils.load_config()
    xc = XenoCanto(cfg)
    summary = []

    if args.group in ("targets", "all"):
        root = utils.path(cfg, "raw_xc")
        for s in cfg["species"]:
            if args.only and args.only != s["code"]:
                continue
            gen, sp = s["scientific"].split()[:2]
            summary.append((s["code"], *run_species(
                xc, gen, sp, s["code"], root / s["code"],
                cfg["xeno_canto"]["max_per_species"], root / "metadata.csv", args.dry_run)))

    if args.group in ("unknown", "all"):
        root = utils.path(cfg, "raw_unknown")
        for name in cfg["unknown_species"]:
            if args.only and args.only != name:
                continue
            gen, sp = name.split()[:2]
            summary.append((name, *run_species(
                xc, gen, sp, "unknown", root / f"{gen}_{sp}",
                cfg["xeno_canto"]["max_per_unknown_species"], root / "metadata.csv", args.dry_run)))

    print("\nSummary (name, available, %s):" % ("would take" if args.dry_run else "downloaded"))
    for name, avail, got in summary:
        flag = "  <-- below 40, consider swapping" if avail < 40 and name in {s["code"] for s in cfg["species"]} else ""
        print(f"  {name:30s} {avail:5d} {got:5d}{flag}")


if __name__ == "__main__":
    main()
