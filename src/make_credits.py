"""Recordist credits and per-licence counts for every recording used in the splits.

Xeno-canto and ESC-50 licences require attribution. This lists each recording that
produced at least one clip in data/splits.csv, with recordist, licence and link.

    python -m src.make_credits          ->  CREDITS.md, reports/licence_summary.csv
"""
from __future__ import annotations

import re

import pandas as pd

from src import utils


def short_licence(lic: str) -> str:
    """'https://creativecommons.org/licenses/by-nc-sa/4.0/' or the long English name -> 'CC BY-NC-SA 4.0'."""
    s = str(lic).strip()
    if "publicdomain/zero" in s:
        return "CC0 1.0"
    m = re.search(r"licenses/([a-z\-]+)/([\d.]+)", s)
    if m:
        return f"CC {m.group(1).upper()} {m.group(2)}"
    if s.upper().startswith("CC "):
        return s
    words = {"Attribution": "BY", "NonCommercial": "NC", "ShareAlike": "SA", "NoDerivs": "ND", "NoDerivatives": "ND"}
    m = re.search(r"Creative Commons (.+?) ([\d.]+)$", s)
    if m:
        parts = [words.get(w, w) for w in re.split(r"[-\s]+", m.group(1)) if w in words]
        return f"CC {'-'.join(parts)} {m.group(2)}"
    return s or "unknown"


def md(s) -> str:
    return str(s).replace("|", "/").strip()


def main() -> None:
    cfg = utils.load_config()
    sp = pd.read_csv(utils.path(cfg, "splits"))
    used = (sp.groupby("recording_id")
            .agg(clips=("clip_path", "size"), split=("split", "first"), cls=("class", "first")).reset_index())
    man = pd.read_csv(utils.ROOT / "data" / "raw" / "manifest.csv").drop_duplicates("recording_id")
    df = used.merge(man[["recording_id", "species", "source", "recordist", "lic", "url", "country"]],
                    on="recording_id", how="left")
    missing = df["source"].isna().sum()
    assert missing == 0, f"{missing} used recordings are not in manifest.csv"
    df["licence"] = df["lic"].map(short_licence)
    english = {s["scientific"]: s["english"] for s in cfg["species"]}

    lic_sum = (df.groupby(["source", "licence"]).agg(recordings=("recording_id", "size"), clips=("clips", "sum"))
               .reset_index().sort_values(["source", "recordings"], ascending=[True, False]))
    lic_sum.to_csv(utils.path(cfg, "reports") / "licence_summary.csv", index=False)

    birds = df[df["source"] != "esc50"].copy()
    esc = df[df["source"] == "esc50"]
    L = ["# Credits", "",
         "BirdCount was trained and tested on clips cut from the recordings below. The audio itself is **not** "
         "included in this repository; only code, derived results and models are. Every recording keeps its "
         "original licence; follow the link to get the audio and full licence terms.", "",
         f"- **Xeno-canto** (https://xeno-canto.org): {len(birds)} recordings by "
         f"{birds['recordist'].nunique()} recordists, including {int((birds['source'] != 'xeno-canto').sum())} "
         "Xeno-canto recordings obtained through the BirdCLEF 2024 Kaggle dataset.",
         f"- **ESC-50** (K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015; "
         f"https://github.com/karolpiczak/ESC-50): {len(esc)} five-second clips ({int(esc['clips'].sum())} one-second "
         "clips) used as the `noise` class and as background "
         "noise for augmentation and soundscapes. ESC-50 is licensed CC BY-NC 3.0; clip authors are credited in "
         "the ESC-50 repository (`meta/esc50.csv` and the Freesound sources).", "",
         "## Licences", "", "| Source | Licence | Recordings | Clips |", "|---|---|---|---|"]
    L += [f"| {r.source} | {r.licence} | {r.recordings} | {r.clips} |" for r in lic_sum.itertuples()]
    L += ["", "Several Xeno-canto licences are NonCommercial and/or NoDerivatives. BirdCount is a non-commercial "
          "university project and redistributes no audio.", "",
          "## Bird recordings (Xeno-canto)", "",
          "Grouped by species. *Clips* = number of 1 s clips cut from that recording.", ""]
    birds["species_name"] = birds["species"].map(lambda s: f"{english[s]} (*{s}*)" if s in english else f"*{s}*")
    target = birds[birds["cls"] != "unknown"]
    other = birds[birds["cls"] == "unknown"]
    for title, part in (("Target species", target), ("Other birds (`unknown` class)", other)):
        L += [f"### {title}", ""]
        for sp_name, g in part.groupby("species_name", sort=True):
            L += [f"**{sp_name}**: {len(g)} recordings", "", "| Recording | Recordist | Country | Licence | Clips |",
                  "|---|---|---|---|---|"]
            for r in g.sort_values("recording_id").itertuples():
                rid = r.recording_id.replace("xc_", "XC")
                L.append(f"| [{rid}]({r.url}) | {md(r.recordist)} | {md(r.country) if pd.notna(r.country) else ''} | "
                         f"{r.licence} | {r.clips} |")
            L.append("")
    (utils.ROOT / "CREDITS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(lic_sum.to_string(index=False))
    print(f"CREDITS.md: {len(birds)} bird recordings, {birds['recordist'].nunique()} recordists, {len(esc)} ESC-50 clips")


if __name__ == "__main__":
    main()
