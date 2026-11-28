"""Phase 7 error analysis, after the human listening check.

Reads reports/phase7/error_analysis_listen.csv (listen_group filled in by ear), then
  - writes reports/phase7/error_listen_summary.json,
  - draws 3 example spectrograms, one per main error pattern
    (reports/figures/p7_error_examples_listened.png),
  - rebuilds reports/phase7/results.md so it includes the listened groups.

    python -m src.error_listen
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import utils
from src.evaluate import write_markdown
from src.features import load_split


def main() -> None:
    cfg = utils.load_config()
    p7 = utils.path(cfg, "reports") / "phase7"
    df = pd.read_csv(p7 / "error_analysis_listen.csv").rename(columns={"TRUE": "true"})
    df["listen_group"] = df["listen_group"].fillna("").astype(str).str.strip().str.lower()
    done = df[df["listen_group"] != ""].copy()
    if done.empty:
        raise SystemExit("listen_group is empty: fill in error_analysis_listen.csv first")
    done["recording"] = done["clip_path"].str.extract(r"/([^/]+)_\d+\.wav$")[0]

    patterns = (done.groupby(["true", "pred", "listen_group"])
                .agg(clips=("clip_path", "size"), recordings=("recording", "nunique"))
                .reset_index().sort_values("clips", ascending=False))
    summary = {
        "n_listened": int(len(done)), "n_total": int(len(df)),
        "groups": done["listen_group"].value_counts().to_dict(),
        "patterns": patterns.to_dict("records"),
        "recordings": done["recording"].value_counts().to_dict(),
    }
    (p7 / "error_listen_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # one example per main pattern: the most confident mistake in that pattern
    ex = []
    for r in patterns.head(3).itertuples():
        m = done[(done["true"] == r.true) & (done["pred"] == r.pred) & (done["listen_group"] == r.listen_group)]
        ex.append(m.sort_values("confidence", ascending=False).iloc[0])
    test = load_split("test")
    paths = np.asarray(test["clip_path"]).astype(str)
    fig, axes = plt.subplots(1, len(ex), figsize=(4.2 * len(ex), 3.4))
    for ax, r in zip(np.atleast_1d(axes), ex):
        i = int(np.flatnonzero(paths == r["clip_path"])[0])
        ax.imshow(test["X"][i].T, origin="lower", aspect="auto", cmap="viridis", vmin=-128, vmax=127)
        ax.set_title(f"label {r['true']} -> model {r['pred']} ({r['confidence']:.2f})\n"
                     f"by ear: {r['listen_group']} · {r['recording']}", fontsize=8)
        ax.set_xlabel("frame (20 ms)")
        ax.set_ylabel("mel channel")
    fig.tight_layout()
    out = utils.path(cfg, "reports") / "figures" / "p7_error_examples_listened.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)

    write_markdown(json.loads((p7 / "results.json").read_text(encoding="utf-8")), p7 / "results.md")
    print(json.dumps({k: summary[k] for k in ("n_listened", "groups", "recordings")}, indent=1))
    print("examples:", [f"{r['true']}->{r['pred']} {r['clip_path']}" for r in ex])
    print("wrote", out.name, "error_listen_summary.json, results.md")


if __name__ == "__main__":
    main()
