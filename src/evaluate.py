"""Phase 7 - evaluation: every number from data the model never saw in training or tuning.

Usage (from birdcount/):  python -m src.evaluate [--skip-robustness]

Sections (results in reports/phase7/, tables also as results.md for the report)
  7.2 clip level   deployed int8 model on the test split: acc, macro F1, top-2 accuracy,
                   per-class P/R/F1 (confusion matrix figure comes from eval_host.py)
  7.3 table        baseline, Tiny w32/w48/w64 (round 1), w64+mixup (round 2), deployed
                   w80 early-stride (round 3), reference. Float test F1 mean +- sd over 3
                   seeds; int8 / size / arena / MACs / latency for the seed picked by VAL
  robustness       clip macro F1 vs SNR (0, 5, 10, 20 dB): bird test clips mixed with
                   test-split noise clips, int8 model
  count level      absolute / relative count error per species per soundscape (from L2)
  7.4 ablations    no noise aug / no unknown class / 32 mels (Kaggle) and PTQ vs QAT
  7.5 errors       20 most confident int8 mistakes -> listening sheet + 3 spectrograms
Latency is an ESTIMATE: MACs / (macs_per_cycle x 64 MHz) + frontend; see config tinyml.
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src import utils
from src.features import extract, load_split, to_model_input
from src.quantize import convert, count_macs, graph_report, load_keras, representative, tflite_predict

RUN_GROUPS = [  # (label, runs dir, run-name prefix); seeds _s0.._s2
    ("BirdCount-Tiny w32 (r1)", "runs/kaggle/runs", "tiny_w32_b4"),
    ("BirdCount-Tiny w48 (r1)", "runs/kaggle/runs", "tiny_w48_b4"),
    ("BirdCount-Tiny w64 (r1)", "runs/kaggle/runs", "tiny_w64_b4"),
    ("Tiny w64 + mixup (r2)", "runs/kaggle_sweep/runs", "tiny_w64_b4_mx"),
    ("Tiny w80 early-stride + mixup (r3, DEPLOYED)", "runs/kaggle_r3/runs", "tiny_w80_b4_es_mx_e90"),
    ("Reference CNN", "runs/kaggle/runs", "ref"),
]


def est_latency_ms(macs: int, cfg: dict) -> float:
    t = cfg["tinyml"]
    return macs / (t["est_macs_per_cycle"] * t["cpu_mhz"] * 1e6) * 1e3 + t["est_frontend_ms"]


def table_row(label: str, rdir: str, prefix: str, cfg: dict, test: dict, val: dict, n_cls: int) -> dict:
    runs = [os.path.join(rdir, f"{prefix}_s{s}") for s in range(3)]
    fl_test, fl_val, models = [], [], []
    for r in runs:
        m, _ = load_keras(r, n_cls)
        models.append(m)
        fl_val.append(f1_score(val["y"], m.predict(to_model_input(val["X"]), batch_size=1024, verbose=0).argmax(1),
                               average="macro"))
        fl_test.append(f1_score(test["y"], m.predict(to_model_input(test["X"]), batch_size=1024,
                                                     verbose=0).argmax(1), average="macro"))
    pick = int(np.argmax(fl_val))                       # same rule as deployment: best VAL seed
    row = {"model": label, "params": int(models[pick].count_params()), "picked_seed": pick,
           "val_f1_float_mean": float(np.mean(fl_val)),
           "test_f1_float_mean": float(np.mean(fl_test)), "test_f1_float_sd": float(np.std(fl_test, ddof=1)),
           "test_f1_float_picked": float(fl_test[pick])}
    if prefix == "ref":                                 # plan table: n/a for the reference
        row.update(size_kb=row["params"] * 4 / 1024, size_note="float32 weights")
        return row
    b = convert(models[pick], representative(cfg, 400, cfg["seed"], pin_range=True))
    g = graph_report(b)
    macs = count_macs(models[pick])
    row.update(size_kb=len(b) / 1024, arena_kb=g["activation_plan_bytes"] / 1024, macs_m=macs / 1e6,
               est_latency_ms=est_latency_ms(macs, cfg),
               test_f1_int8_picked=float(f1_score(test["y"], tflite_predict(b, test["X"]).argmax(1),
                                                  average="macro")))
    return row


def clip_level(cfg: dict, classes: list[str], test: dict) -> dict:
    b = (utils.ROOT / cfg["deploy"]["int8_tflite"]).read_bytes()
    p = tflite_predict(b, test["X"])
    y = test["y"].astype(int)
    top2 = float(np.mean([yy in np.argsort(pp)[-2:] for pp, yy in zip(p, y)]))
    rep = classification_report(y, p.argmax(1), labels=list(range(len(classes))), target_names=classes,
                                output_dict=True, zero_division=0)
    return {"acc": float(accuracy_score(y, p.argmax(1))), "macro_f1": float(f1_score(y, p.argmax(1), average="macro")),
            "top2_acc": top2, "per_class": {c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score")}
                                            for c in classes}, "probs": p}


def robustness(cfg: dict, classes: list[str], snrs=(0, 5, 10, 20)) -> dict:
    sp = pd.read_csv(utils.path(cfg, "splits"))
    te = sp[sp["split"] == "test"]
    birds, noise = te[te["class"] != "noise"].reset_index(drop=True), te[te["class"] == "noise"]
    rng = np.random.default_rng(cfg["seed"])
    nz = [sf.read(utils.ROOT / p, dtype="float32")[0] for p in noise["clip_path"]]
    b = (utils.ROOT / cfg["deploy"]["int8_tflite"]).read_bytes()
    y = birds["label"].to_numpy(int)
    labels = sorted(set(y))
    rms = lambda a: np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-9
    out = {}
    for snr in [None, *snrs]:
        X = np.empty((len(birds), 49, cfg["features"]["frontend"]["num_channels"]), np.int8)
        for i, p in enumerate(birds["clip_path"]):
            s = sf.read(utils.ROOT / p, dtype="float32")[0]
            if snr is not None:
                n = nz[rng.integers(len(nz))]
                s = s + n * (rms(s) / rms(n) / 10 ** (snr / 20))
                s = s / max(1.0, np.abs(s).max())       # no clipping (gain normalisation)
            X[i] = extract(np.clip(np.round(s * 32767), -32768, 32767).astype(np.int16))
        pr = tflite_predict(b, X).argmax(1)
        key = "clean" if snr is None else f"{snr} dB"
        out[key] = float(f1_score(y, pr, labels=labels, average="macro"))
        print(f"  robustness {key:>6s}: macro F1 (8 bird classes, noise prediction = error) {out[key]:.4f}", flush=True)
    return out


def noisy_test_set(cfg: dict, snr: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Bird test clips (+unknown) mixed with test-split noise clips at a fixed SNR -> int8 features, labels."""
    sp = pd.read_csv(utils.path(cfg, "splits"))
    te = sp[sp["split"] == "test"]
    birds, noise = te[te["class"] != "noise"].reset_index(drop=True), te[te["class"] == "noise"]
    rng = np.random.default_rng(seed)
    nz = [sf.read(utils.ROOT / p, dtype="float32")[0] for p in noise["clip_path"]]
    rms = lambda a: np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-9
    X = np.empty((len(birds), 49, cfg["features"]["frontend"]["num_channels"]), np.int8)
    for i, p in enumerate(birds["clip_path"]):
        s = sf.read(utils.ROOT / p, dtype="float32")[0]
        n = nz[rng.integers(len(nz))]
        s = s + n * (rms(s) / rms(n) / 10 ** (snr / 20))
        s = s / max(1.0, np.abs(s).max())
        X[i] = extract(np.clip(np.round(s * 32767), -32768, 32767).astype(np.int16))
    return X, birds["label"].to_numpy(int)


def noise_aug_ablation(cfg: dict, classes: list[str], snrs=(0, 5, 10)) -> dict:
    """With vs without background-noise augmentation, on the SAME noisy test clips (float, 3 seeds)."""
    groups = {"deployed (noise aug)": [f"runs/kaggle_r3/runs/tiny_w80_b4_es_mx_e90_s{s}" for s in range(3)],
              "no noise aug": [f"runs/kaggle_ablation/runs/tiny_w80_b4_es_mx_e90_abl-nonoise_s{s}" for s in range(3)]}
    models = {g: [load_keras(r, len(classes))[0] for r in runs] for g, runs in groups.items()}
    out = {g: {} for g in groups}
    for snr in snrs:
        X, y = noisy_test_set(cfg, snr, cfg["seed"])
        labels = sorted(set(y))
        for g, ms in models.items():
            f = [f1_score(y, m.predict(to_model_input(X), batch_size=1024, verbose=0).argmax(1), labels=labels,
                          average="macro") for m in ms]
            out[g][f"{snr} dB"] = (float(np.mean(f)), float(np.std(f, ddof=1)))
            print(f"  noise-aug ablation {snr:2d} dB  {g:22s} {np.mean(f):.4f} ± {np.std(f, ddof=1):.4f}", flush=True)
    return out


def count_level(cfg: dict) -> pd.DataFrame:
    s = json.loads((utils.path(cfg, "reports") / "l2_summary.json").read_text())["test_tuned"]
    rows = []
    for scen, v in s.items():
        if scen == "noise_only":
            continue
        for sp, r in v["per_species"].items():
            rows.append({"scenario": scen, "species": sp, "true": r["n_true"], "counted": r["n_det"],
                         "abs_error": r["n_det"] - r["n_true"],
                         "rel_error_%": None if not r["n_true"] else round(100 * (r["n_det"] - r["n_true"]) / r["n_true"], 1)})
    return pd.DataFrame(rows)


def ablations(cfg: dict, classes: list[str], test: dict, val: dict) -> dict:
    out = {}
    deployed = [f"runs/kaggle_r3/runs/tiny_w80_b4_es_mx_e90_s{s}" for s in range(3)]
    ab_dir = "runs/kaggle_ablation/runs"
    unk = classes.index("unknown")
    targets = [i for i, c in enumerate(classes) if c not in ("noise", "unknown")]

    def seeds_f1(runs, overlay=None):
        prev = os.environ.pop("BIRDCOUNT_OVERLAY", None)
        if overlay:
            os.environ["BIRDCOUNT_OVERLAY"] = overlay
        from src import features
        features._cfg.cache_clear()
        c = utils.load_config()
        cl = utils.class_names(c)
        te, va = load_split("test"), load_split("val")
        res = {"val": [], "test": [], "unknown_as_target": []}
        for r in runs:
            m, _ = load_keras(r, len(cl))
            m_in = lambda d: m.predict(to_model_input(d["X"]), batch_size=1024, verbose=0).argmax(1)
            for name, d in (("val", va), ("test", te)):
                # same footing for every variant: clips that are not `unknown`, macro F1 over the
                # 8 shared classes (7 species + noise); an `unknown` prediction counts as an error
                keep = d["y"] != unk
                res[name].append(float(f1_score(d["y"][keep], m_in({"X": d["X"][keep]}), average="macro",
                                                labels=[i for i in range(len(classes)) if i != unk])))
            pt = m_in({"X": te["X"][te["y"] == unk]})
            res["unknown_as_target"].append(float(np.isin(pt, targets).mean()))
        os.environ.pop("BIRDCOUNT_OVERLAY", None)
        if prev:
            os.environ["BIRDCOUNT_OVERLAY"] = prev
        features._cfg.cache_clear()
        return {k: (float(np.mean(v)), float(np.std(v, ddof=1))) for k, v in res.items()}

    out["deployed (all augs, unknown class, 40 mels)"] = seeds_f1(deployed)
    for o in cfg["ablation"]["overlays"]:
        runs = [f"{ab_dir}/tiny_w80_b4_es_mx_e90_abl-{o}_s{s}" for s in range(3)]
        if all(os.path.exists(os.path.join(r, "weights.npz")) for r in runs):
            out[o] = seeds_f1(runs, o)
        else:
            out[o] = "not run yet"
    q = utils.path(cfg, "reports") / "phase7" / "qat_vs_ptq.json"
    out["ptq_vs_qat"] = json.loads(q.read_text()) if q.exists() else "not run yet"
    return out


def error_analysis(cfg: dict, classes: list[str], test: dict, probs: np.ndarray, n: int = 20) -> pd.DataFrame:
    y, pred = test["y"].astype(int), probs.argmax(1)
    wrong = np.flatnonzero(pred != y)
    worst = wrong[np.argsort(-probs[wrong, pred[wrong]])][:n]
    sp = pd.read_csv(utils.path(cfg, "splits")).set_index("clip_path")
    birds = {c for c in classes if c not in ("noise", "unknown")}
    rows = []
    for i in worst:
        t, p = classes[y[i]], classes[pred[i]]
        a = sf.read(utils.ROOT / str(test["clip_path"][i]), dtype="float32")[0]
        rms_db = 20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-9)
        tag = ("confusable species" if t in birds and p in birds else
               "other bird called a target" if t == "unknown" and p in birds else
               "target called other bird" if t in birds and p == "unknown" else
               "missed as noise" if p == "noise" else "noise called a bird" if t == "noise" else "other")
        if rms_db < -34:
            tag += " + very faint"
        cp = str(test["clip_path"][i])
        rows.append({"clip_path": cp, "true": t, "pred": p, "confidence": round(float(probs[i, pred[i]]), 3),
                     "p_true": round(float(probs[i, y[i]]), 3), "rms_dbfs": round(rms_db, 1), "auto_tag": tag,
                     "species_detail": sp.loc[cp, "species"] if cp in sp.index else "",
                     "recordist": sp.loc[cp, "recordist"] if cp in sp.index else "",
                     "listen_group": "", "notes": ""})
    df = pd.DataFrame(rows)
    # 3 example spectrograms, distinct auto tags
    ex = df.drop_duplicates("auto_tag").head(3)
    fig, axes = plt.subplots(1, len(ex), figsize=(4 * len(ex), 3.2))
    for ax, (_, r) in zip(np.atleast_1d(axes), ex.iterrows()):
        i = int(np.flatnonzero(test["clip_path"] == r["clip_path"])[0])
        ax.imshow(test["X"][i].T, origin="lower", aspect="auto", cmap="viridis", vmin=-128, vmax=127)
        ax.set_title(f"true {r['true']} -> pred {r['pred']} ({r['confidence']:.2f})\n{r['auto_tag']}", fontsize=8)
        ax.set_xlabel("frame (20 ms)"); ax.set_ylabel("mel channel")
    fig.tight_layout()
    fig.savefig(utils.path(cfg, "reports") / "figures" / "p7_error_examples.png", dpi=110)
    plt.close(fig)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-robustness", action="store_true")
    ap.add_argument("--only-ablations", action="store_true")
    a = ap.parse_args()
    cfg = utils.load_config()
    classes = utils.class_names(cfg)
    rdir = utils.path(cfg, "reports") / "phase7"
    rdir.mkdir(parents=True, exist_ok=True)
    test, val = load_split("test"), load_split("val")
    res_file = rdir / "results.json"
    res = json.loads(res_file.read_text()) if res_file.exists() else {}

    if not a.only_ablations:
        print("7.2 clip level (deployed int8, test split) ...")
        cl = clip_level(cfg, classes, test)
        probs = cl.pop("probs")
        res["clip_level"] = cl
        print(f"  acc {cl['acc']:.4f}  macro F1 {cl['macro_f1']:.4f}  top-2 acc {cl['top2_acc']:.4f}")

        print("7.3 results table ...")
        bl = json.loads((utils.path(cfg, "reports") / "baseline_report.json").read_text())
        rows = [{"model": "Baseline (MFCC + LR)", "params": bl["n_features"] * len(classes) + len(classes),
                 "val_f1_float_mean": bl["val"]["macro_f1"], "test_f1_float_mean": bl["test"]["macro_f1"]}]
        for label, d, prefix in RUN_GROUPS:
            rows.append(table_row(label, d, prefix, cfg, test, val, len(classes)))
            print(f"  {rows[-1]}", flush=True)
        res["table"] = rows

        if not a.skip_robustness:
            print("robustness: macro F1 vs SNR ...")
            res["robustness_snr"] = robustness(cfg, classes)
            r = res["robustness_snr"]
            fig, ax = plt.subplots(figsize=(5, 3.4))
            xs = [0, 5, 10, 20]
            ax.plot(xs, [r[f"{s} dB"] for s in xs], "o-", label="int8, noisy")
            ax.axhline(r["clean"], ls="--", c="grey", label=f"clean ({r['clean']:.2f})")
            ax.set_xlabel("SNR (dB)"); ax.set_ylabel("macro F1 (bird classes)"); ax.set_xticks(xs)
            ax.set_title("Robustness to campus noise (test clips)"); ax.legend(); fig.tight_layout()
            fig.savefig(utils.path(cfg, "reports") / "figures" / "p7_f1_vs_snr.png", dpi=110)
            plt.close(fig)

        cnt = count_level(cfg)
        cnt.to_csv(rdir / "count_error.csv", index=False)
        res["count_level"] = cnt.to_dict("records")

        err = error_analysis(cfg, classes, test, probs)
        err.to_csv(rdir / "error_analysis_listen.csv", index=False)
        res["error_tags"] = err["auto_tag"].value_counts().to_dict()
        print("7.5 worst 20 mistakes, auto tags:", res["error_tags"])

    print("7.4 ablations ...")
    res["ablations"] = ablations(cfg, classes, test, val)
    for k, v in res["ablations"].items():
        print(f"  {k}: {v}")
    if os.path.exists("runs/kaggle_ablation/runs/tiny_w80_b4_es_mx_e90_abl-nonoise_s2/weights.npz"):
        res["noise_aug_under_noise"] = noise_aug_ablation(cfg, classes)
    res_file.write_text(json.dumps(res, indent=2, default=float))
    write_markdown(res, rdir / "results.md")
    print(f"-> {rdir.relative_to(utils.ROOT)}/results.json, results.md")


def listened_section(csv_path) -> list[str]:
    """Markdown lines for the human listening check, if error_analysis_listen.csv has been filled in."""
    if not os.path.exists(csv_path):
        return []
    df = pd.read_csv(csv_path).rename(columns={"TRUE": "true"})   # Excel turns the header into a boolean
    df["listen_group"] = df["listen_group"].fillna("").astype(str).str.strip().str.lower()
    done = df[df["listen_group"] != ""]
    if done.empty:
        return []
    L = ["", f"After listening ({len(done)} of {len(df)} clips checked by ear):", "",
         "| True → predicted | Clips | Recordings | Listen group |", "|---|---|---|---|"]
    g = (done.assign(rec=done["clip_path"].str.extract(r"(xc_\d+|[a-z]+_\d+)_\d+\.wav$")[0])
         .groupby(["true", "pred", "listen_group"]).agg(clips=("clip_path", "size"), recs=("rec", "nunique"))
         .reset_index().sort_values("clips", ascending=False))
    L += [f"| {r.true} → {r.pred} | {r.clips} | {r.recs} | {r.listen_group} |" for r in g.itertuples()]
    L += ["", "Totals: " + ", ".join(f"{k} {v}" for k, v in done["listen_group"].value_counts().items()), ""]
    return L


def write_markdown(res: dict, path) -> None:
    L = ["# BirdCount - Phase 7 results", ""]
    if "table" in res:
        L += ["## Model comparison (test split, clips from recordists never seen in training)", "",
              "| Model | Params | Size (KB) | Macro F1 float (mean ± sd, 3 seeds) | Macro F1 int8 | Arena (KB) | MACs (M) | Est. latency (ms) |",
              "|---|---|---|---|---|---|---|---|"]
        for r in res["table"]:
            fl = f"{r['test_f1_float_mean']:.3f}" + (f" ± {r['test_f1_float_sd']:.3f}" if "test_f1_float_sd" in r else "")
            g = lambda k, f: f.format(r[k]) if k in r else "n/a"
            L.append(f"| {r['model']} | {r['params']:,} | {g('size_kb', '{:.1f}')} | {fl} | "
                     f"{g('test_f1_int8_picked', '{:.3f}')} | {g('arena_kb', '{:.1f}')} | {g('macs_m', '{:.2f}')} | "
                     f"{g('est_latency_ms', '{:.0f}')} |")
        L += ["", "int8 / size / arena / MACs / latency: the seed with the best VALIDATION F1. Arena = activation "
              "buffers (TFLM greedy planner replica). Latency = ESTIMATE from MACs, not measured.", ""]
    if "clip_level" in res:
        c = res["clip_level"]
        L += ["## Clip level, deployed int8 model (test)", "",
              f"accuracy {c['acc']:.3f} · macro F1 {c['macro_f1']:.3f} · top-2 accuracy {c['top2_acc']:.3f}", "",
              "| Class | Precision | Recall | F1 |", "|---|---|---|---|"]
        L += [f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1-score']:.3f} |" for k, v in c["per_class"].items()]
        L.append("")
    if "robustness_snr" in res:
        L += ["## Robustness (bird test clips + test-split noise)", "", "| SNR | clean | 20 dB | 10 dB | 5 dB | 0 dB |",
              "|---|---|---|---|---|---|",
              "| macro F1 | " + " | ".join(f"{res['robustness_snr'][k]:.3f}" for k in ("clean", "20 dB", "10 dB", "5 dB", "0 dB")) + " |", ""]
    if "count_level" in res:
        L += ["## Count error per species per soundscape (test soundscapes, tuned thresholds)", "",
              "| Scenario | Species | True | Counted | Abs. error | Rel. error % |", "|---|---|---|---|---|---|"]
        L += [f"| {r['scenario']} | {r['species']} | {r['true']} | {r['counted']} | {r['abs_error']:+d} | "
              f"{'' if r['rel_error_%'] is None else r['rel_error_%']} |" for r in res["count_level"]]
        L += ["", "Counts are detection events per species: an activity index, not a number of individual birds.", ""]
    if "ablations" in res:
        L += ["## Ablations (w80 early-stride, 3 seeds, mean ± sd)", "",
              "| Variant | Val macro F1 | Test macro F1 | Test 'unknown' clips called a target |", "|---|---|---|---|"]
        for k, v in res["ablations"].items():
            if k == "ptq_vs_qat":
                continue
            if isinstance(v, str):
                L.append(f"| {k} | {v} | | |")
            else:
                L.append(f"| {k} | {v['val'][0]:.3f} ± {v['val'][1]:.3f} | {v['test'][0]:.3f} ± {v['test'][1]:.3f} | "
                         f"{100 * v['unknown_as_target'][0]:.1f}% |")
        L += ["", "Shared footing: clips that are not `unknown`, macro F1 over the 7 species + noise.", ""]
        na = res.get("noise_aug_under_noise")
        if na:
            snrs = list(next(iter(na.values())).keys())
            L += ["With vs without background-noise augmentation on the same noisy test clips (float, 3 seeds):", "",
                  "| Model | " + " | ".join(snrs) + " |", "|---|" + "---|" * len(snrs)]
            L += [f"| {g} | " + " | ".join(f"{v[s][0]:.3f} ± {v[s][1]:.3f}" for s in snrs) + " |" for g, v in na.items()]
        q = res["ablations"].get("ptq_vs_qat")
        if isinstance(q, dict):
            L += ["", "| Quantization | Val macro F1 | Test macro F1 |", "|---|---|---|"]
            for k in ("float", "ptq_int8", "qat_int8"):
                L.append(f"| {k} | {q['val'][k]:.3f} | {q['test'][k]:.3f} |")
        L.append("")
    if "error_tags" in res:
        L += ["## Error analysis: 20 most confident int8 mistakes (auto tags; listen and confirm in "
              "error_analysis_listen.csv)", ""]
        L += [f"- {k}: {v}" for k, v in res["error_tags"].items()]
        L += listened_section(path.parent / "error_analysis_listen.csv")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
