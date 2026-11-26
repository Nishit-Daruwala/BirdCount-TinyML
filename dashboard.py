"""BirdCount dashboard (plan: live demo for the viva / presentation).

Run (from birdcount/):  .venv\\Scripts\\streamlit run dashboard.py

Tabs
  Count birds    pick a test soundscape or upload a WAV -> the device simulator (same features,
                 same int8 model, same counting rules as the firmware) -> detection timeline,
                 species activity, detection list with audio playback, and scores against the
                 ground truth when the soundscape has one
  Single clip    one 1 s clip -> class probabilities from the int8 model
  Model          clip-level test results + confusion matrix
  Resources      size, arena, MACs, latency estimate vs the TinyML budget
"""
from __future__ import annotations

import io
import json
import os
import tempfile

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import altair as alt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from src import utils
from src.audio import load_mono, to_int16
from src.features import extract
from src.stream_sim import Int8Model, count_events, run_device

st.set_page_config(page_title="BirdCount", page_icon="🐦", layout="wide")
CFG = utils.load_config()
CLASSES = utils.class_names(CFG)
NAMES = {s["code"]: s["english"] for s in CFG["species"]} | {"noise": "Noise", "unknown": "Other bird"}
SKIP = {CLASSES.index("noise"), CLASSES.index("unknown")}
TARGETS = [i for i in range(len(CLASSES)) if i not in SKIP]
SR = CFG["audio"]["sample_rate"]
REPORTS = utils.path(CFG, "reports")


@st.cache_resource
def model() -> Int8Model:
    return Int8Model((utils.ROOT / CFG["deploy"]["int8_tflite"]).read_bytes())


def tuned() -> tuple[int, np.ndarray]:
    f = REPORTS / "l2_thresholds.json"
    if f.exists():
        t = json.loads(f.read_text())
        return t["smooth_windows"], np.array(t["thresholds"])
    return CFG["stream"]["smooth_windows"], np.full(len(CLASSES), CFG["stream"]["default_threshold"])


def windows(audio: np.ndarray, key: str, minutes: float) -> tuple[np.ndarray, np.ndarray]:
    """Device loop over the first `minutes`; results kept per (recording, minutes) for this session,
    so changing thresholds / smoothing only replays the counting rules."""
    store = st.session_state.setdefault("windows", {})
    if (key, minutes) not in store:
        bar = st.progress(0.0, text="Running the device loop (0.5 s hop, int8 model) ...")
        times, probs, _ = run_device(audio[: int(minutes * 60 * SR)], model(), CFG,
                                     progress=lambda f: bar.progress(f, text=f"Device loop {f:.0%}"))
        bar.empty()
        store[(key, minutes)] = (times, probs)
    return store[(key, minutes)]


@st.cache_data(show_spinner="Loading audio ...", max_entries=4)
def load_path(path: str) -> np.ndarray:
    return to_int16(load_mono(path, SR))


def load_audio(src) -> np.ndarray:
    """Any WAV/MP3/FLAC -> mono int16 at 16 kHz (what the microphone driver delivers)."""
    if isinstance(src, (str, os.PathLike)):
        return load_path(str(src))
    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(src.name)[1], delete=False) as f:
        f.write(src.getbuffer())
    try:
        return to_int16(load_mono(f.name, SR))
    finally:
        os.unlink(f.name)


def wav_bytes(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    sf.write(b, a, SR, format="WAV", subtype="PCM_16")
    return b.getvalue()


def match_flags(dets: pd.DataFrame, truth: pd.DataFrame, tol: float) -> tuple[pd.Series, pd.DataFrame]:
    used = np.zeros(len(truth), bool)
    ok = []
    for _, d in dets.iterrows():
        cand = np.where(~used & (truth["class"].to_numpy() == d["code"]) &
                        (truth["onset_s"].to_numpy() - tol <= d["time_s"]) &
                        (d["time_s"] <= truth["offset_s"].to_numpy() + tol))[0]
        if len(cand):
            used[cand[0]] = True
        ok.append(bool(len(cand)))
    return pd.Series(ok, index=dets.index), truth.assign(found=used)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🐦 BirdCount")
st.sidebar.caption("TinyML bird counter · int8 DS-CNN · simulated Arduino Nano 33 BLE Sense")
smooth0, thr0 = tuned()
st.sidebar.subheader("Counting rules")
smooth = st.sidebar.select_slider("Smoothing (windows of 0.5 s)", [1, 2, 3], value=int(smooth0),
                                  help="Tuned on the validation soundscapes; the plan default is 3.")
scale = st.sidebar.slider("Threshold offset", -0.3, 0.3, 0.0, 0.05,
                          help="Added to every per-class threshold tuned on validation (0 = as tuned). "
                               "Higher = fewer false alarms, more missed calls.")
thr = np.clip(thr0 + scale, 0.05, 0.99)
st.sidebar.dataframe(pd.DataFrame({"species": [NAMES[CLASSES[c]] for c in TARGETS], "threshold": thr[TARGETS].round(2)}),
                     hide_index=True, width="stretch")
st.sidebar.caption(f"Refractory {CFG['stream']['refractory_sec']} s · match ±{CFG['stream']['match_tol_sec']} s")

tab_count, tab_clip, tab_model, tab_res = st.tabs(["Count birds", "Single clip", "Model", "Resources"])

# ------------------------------------------------------------------ count birds
def count_tab() -> None:
    st.header("Count birds in a recording")
    sdir = utils.path(CFG, "soundscapes") / "test"
    scapes = sorted(p.stem for p in sdir.glob("*.wav")) if sdir.exists() else []
    c1, c2 = st.columns([2, 1])
    source = c1.radio("Audio", ["Test soundscape (has ground truth)", "Upload my own recording"], horizontal=True)
    truth = None
    if source.startswith("Test"):
        if not scapes:
            st.warning("No soundscapes yet: run  python -m src.make_soundscape")
            return
        name = c1.selectbox("Soundscape", scapes, index=scapes.index("busy_afternoon") if "busy_afternoon" in scapes else 0)
        audio = load_audio(sdir / f"{name}.wav")
        key = f"soundscape:{name}"
        truth = pd.read_csv(sdir / f"{name}_truth.csv")
    else:
        up = c1.file_uploader("WAV / MP3 / FLAC (any sample rate; converted to 16 kHz mono)", type=["wav", "mp3", "flac", "ogg"])
        if up is None:
            st.info("Upload a recording to count the birds in it.")
            return
        audio = load_audio(up)
        key = f"upload:{up.name}:{up.size}"
    total_min = len(audio) / SR / 60
    minutes = (c2.slider("Minutes to process", 0.5, max(0.5, round(total_min, 1)), min(5.0, round(total_min, 1)), 0.5,
                         help="About 3 s of laptop time per minute of audio.") if total_min > 0.5 else total_min)
    if c2.button("▶ Run BirdCount", type="primary"):
        st.session_state["ran"] = (key, minutes)
    if st.session_state.get("ran") != (key, minutes):
        st.caption(f"{total_min:.1f} min of audio loaded. Press Run.")
        return

    times, probs = windows(audio, key, minutes)
    cfg = {**CFG, "stream": {**CFG["stream"], "smooth_windows": smooth}}
    dets = pd.DataFrame([(t, CLASSES[c], NAMES[CLASSES[c]], p) for t, c, p in count_events(times, probs, thr, cfg, SKIP)],
                        columns=["time_s", "code", "species", "confidence"])
    hours = minutes / 60

    m1, m2, m3 = st.columns(3)
    m1.metric("Bird events counted", len(dets))
    m2.metric("Audio processed", f"{minutes:.1f} min")
    m3.metric("Windows (0.5 s hop)", len(times))

    if truth is not None:
        truth = truth[truth["onset_s"] < minutes * 60]
        tgt = truth[truth["class"].isin([CLASSES[c] for c in TARGETS])]
        dets["correct"], tgt = match_flags(dets, tgt, CFG["stream"]["match_tol_sec"]) if len(dets) else (pd.Series(dtype=bool), tgt.assign(found=False))
        tp = int(dets["correct"].sum()) if len(dets) else 0
        p = tp / len(dets) if len(dets) else 0.0
        r = tgt["found"].mean() if len(tgt) else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("True target calls", len(tgt))
        n2.metric("Precision", f"{p:.2f}")
        n3.metric("Recall", f"{r:.2f}")
        n4.metric("Event F1", f"{f:.2f}")

    st.subheader("Detection timeline")
    layers = []
    if truth is not None and len(tgt):
        tt = tgt.assign(species=tgt["class"].map(NAMES), status=np.where(tgt["found"], "true call (found)", "true call (missed)"))
        layers.append(alt.Chart(tt).mark_tick(thickness=2, size=18, opacity=0.5).encode(
            x=alt.X("onset_s:Q", title="time (s)"), y=alt.Y("species:N", title=None),
            color=alt.Color("status:N", scale=alt.Scale(domain=["true call (found)", "true call (missed)"],
                                                         range=["#9ca3af", "#f59e0b"]), title="ground truth"),
            tooltip=["species", "onset_s", "snr_db", "status"]))
    if len(dets):
        dd = dets.assign(status=np.where(dets.get("correct", True), "counted", "false alarm") if truth is not None else "counted")
        layers.append(alt.Chart(dd).mark_point(filled=True, size=70).encode(
            x="time_s:Q", y=alt.Y("species:N", title=None),
            shape=alt.Shape("status:N", title="detection"),
            color=alt.Color("confidence:Q", scale=alt.Scale(scheme="blues", domain=[0.3, 1]), title="confidence"),
            tooltip=["species", alt.Tooltip("time_s:Q", format=".1f"), alt.Tooltip("confidence:Q", format=".2f"), "status"]))
    if layers:
        st.altair_chart(alt.layer(*layers).resolve_scale(color="independent").properties(height=280), width="stretch")
    else:
        st.info("No birds counted.")

    if len(dets):
        st.subheader("Species activity")
        bins = max(1.0, minutes / 6)
        act = dets.assign(bin=(dets["time_s"] / 60 // bins * bins).round(1))
        st.altair_chart(alt.Chart(act).mark_bar().encode(
            x=alt.X("bin:O", title=f"minute (bins of {bins:g} min)"), y=alt.Y("count():Q", title="events"),
            color=alt.Color("species:N"), tooltip=["species", "count()"]).properties(height=240), width="stretch")
        per = dets.groupby("species").size().rename("events").to_frame()
        per["events per hour"] = (per["events"] / hours).round(1)
        st.dataframe(per, width="stretch")
        st.caption("Events per hour is an ACTIVITY INDEX (detection events), not a number of individual birds.")

        st.subheader("Listen to a detection")
        shown = dets.assign(time=dets["time_s"].round(1), conf=dets["confidence"].round(2))
        cols = ["time", "species", "conf"] + (["correct"] if "correct" in dets else [])
        sel = st.dataframe(shown[cols], hide_index=True, width="stretch", on_select="rerun",
                           selection_mode="single-row", height=240)
        rows = sel.selection.rows if sel and sel.selection else []
        i = rows[0] if rows else 0
        t = dets.iloc[i]["time_s"]
        a, b = int(max(0, (t - 1.5) * SR)), int(min(len(audio), (t + 0.5) * SR))
        st.caption(f"Window ending at {t:.1f} s → {dets.iloc[i]['species']} ({dets.iloc[i]['confidence']:.2f}). "
                   "Click a row above to pick another.")
        st.audio(wav_bytes(audio[a:b]), format="audio/wav")
        st.download_button("Download birdcount_log.csv",
                           dets[["time_s", "species", "confidence"]].rename(columns={"time_s": "timestamp"}).to_csv(index=False),
                           "birdcount_log.csv", "text/csv")


with tab_count:
    count_tab()

# ------------------------------------------------------------------ single clip
with tab_clip:
    st.header("Classify one clip")
    st.caption("The first 1 s (16,000 samples) goes through the same frontend and int8 model as the device.")
    split = pd.read_csv(utils.path(CFG, "splits"))
    test_clips = split[split["split"] == "test"]
    mode = st.radio("Clip", ["Random test clip", "Upload"], horizontal=True)
    if mode == "Upload":
        up = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "ogg"], key="clip")
        clip, label = (load_audio(up), None) if up else (None, None)
    else:
        cls = st.selectbox("True class", CLASSES, format_func=lambda c: NAMES[c])
        if st.button("🎲 Pick a random test clip") or "clip_row" not in st.session_state or st.session_state.get("clip_cls") != cls:
            st.session_state["clip_row"] = test_clips[test_clips["class"] == cls].sample(1).iloc[0]["clip_path"]
            st.session_state["clip_cls"] = cls
        path = st.session_state["clip_row"]
        clip, label = load_audio(utils.ROOT / path), cls
        st.caption(path)
    if clip is not None:
        clip = clip[:SR] if len(clip) >= SR else np.pad(clip, (0, SR - len(clip)))
        st.audio(wav_bytes(clip), format="audio/wav")
        q = extract(clip)
        pr = model()(q)
        c1, c2 = st.columns([3, 2])
        df = pd.DataFrame({"class": [NAMES[c] for c in CLASSES], "probability": pr})
        c1.altair_chart(alt.Chart(df).mark_bar().encode(x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1])),
                                                         y=alt.Y("class:N", sort="-x", title=None)).properties(height=280),
                        width="stretch")
        top = CLASSES[int(pr.argmax())]
        verdict = "" if label is None else (" ✅" if top == label else f" ❌ (true: {NAMES[label]})")
        c2.metric("Prediction", NAMES[top], f"{pr.max():.0%} confidence")
        c2.write(verdict)
        c2.caption("int8 log-mel features (49 frames × 40 channels) the model sees")
        c2.image(((q.T[::-1].astype(np.float32) + 128) / 255), clamp=True, width="stretch")

# ------------------------------------------------------------------ model
with tab_model:
    st.header("Model quality (test split: recordists never seen in training)")
    r = REPORTS / "phase7" / "results.json"
    if r.exists():
        res = json.loads(r.read_text())
        c = res["clip_level"]
        a1, a2, a3 = st.columns(3)
        a1.metric("Accuracy (int8)", f"{c['acc']:.3f}")
        a2.metric("Macro F1 (int8)", f"{c['macro_f1']:.3f}", help="Target was 0.80")
        a3.metric("Top-2 accuracy", f"{c['top2_acc']:.3f}")
        pc = pd.DataFrame(c["per_class"]).T.rename(index=NAMES).round(3)
        st.dataframe(pc, width="stretch")
        st.subheader("Model comparison")
        st.dataframe(pd.DataFrame(res["table"]).set_index("model")[
            [k for k in ("params", "size_kb", "test_f1_float_mean", "test_f1_float_sd", "test_f1_int8_picked",
                         "arena_kb", "macs_m", "est_latency_ms") if k in pd.DataFrame(res["table"]).columns]].round(3),
            width="stretch")
    cm = REPORTS / "figures" / "l1_confusion_test_int8.png"
    if cm.exists():
        st.image(str(cm), caption="Confusion matrix, int8 model, test clips", width=560)
    snr = REPORTS / "figures" / "p7_f1_vs_snr.png"
    if snr.exists():
        st.image(str(snr), caption="Robustness: macro F1 vs SNR", width=460)

# ------------------------------------------------------------------ resources
with tab_res:
    st.header("TinyML resources vs budget (Arduino Nano 33 BLE Sense)")
    qf = REPORTS / "phase5_quant.json"
    if qf.exists():
        q = json.loads(qf.read_text())
        lat = CFG["stream"]["est_latency_ms"]
        rows = [("Model size (int8 .tflite)", f"{q['model_bytes'] / 1024:.1f} KB", "≤ 100 KB", q["model_bytes"] / 1024 <= 100, "measured"),
                ("Tensor arena (activations)", f"{q['graph']['activation_plan_bytes'] / 1024:.1f} KB", "≤ 64 KB",
                 q["graph"]["activation_plan_bytes"] / 1024 <= 64, "estimate (TFLM planner replica)"),
                ("Compute", f"{q['macs'] / 1e6:.2f} M MACs", "≤ 5 M", q["macs"] / 1e6 <= 5, "counted"),
                ("Latency per window", f"~{lat} ms", "≤ 200 ms", lat <= 200, "ESTIMATE (not measured; needs L3)"),
                ("int8 accuracy drop (test)", f"{q['results']['test']['drop_pts']:+.2f} pts", "≤ 2 pts",
                 q["results"]["test"]["drop_pts"] <= 2, "measured"),
                ("Parameters", f"{q['params']:,}", "20-50k", 20000 <= q["params"] <= 50000, "counted")]
        st.dataframe(pd.DataFrame(rows, columns=["item", "value", "budget", "within budget", "source"]),
                     hide_index=True, width="stretch")
        st.caption(f"Deployed model: {CFG['deploy']['run']} · ops: {', '.join(q['graph']['op_counts'])} · "
                   f"input scale 1/128, zero point 0")
