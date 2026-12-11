"""PPE Compliance Portal - Streamlit front end for the mining PPE detection project."""
import tempfile, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="PPE Compliance Portal", page_icon="⛑️", layout="wide")

# ------------------------------------------------------------------ cached loaders
@st.cache_resource(show_spinner="Loading YOLO weights...")
def get_yolo(path):
    return core.load_yolo(path)

@st.cache_resource(show_spinner="Loading Qwen3-VL-2B (first time downloads ~4 GB)...")
def get_vlm(model_id):
    return core.load_vlm(model_id)

def infer(model_name, img, conf, imgsz, max_tokens):
    """Run one model on one BGR image. Returns dict(dets, seconds, raw)."""
    spec = core.MODELS[model_name]
    if spec["type"] == "yolo":
        dets, dt = core.run_yolo(get_yolo(spec["path"]), img, conf, imgsz)
        return {"dets": dets, "sec": dt, "raw": None}
    dets, dt, raw = core.run_vlm(get_vlm(spec["path"]), img, max_tokens)
    return {"dets": dets, "sec": dt, "raw": raw}

def read_upload(f):
    arr = np.frombuffer(f.getvalue(), np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def show_status(dets):
    level, msg = core.compliance_status(dets)
    {"violation": st.error, "ok": st.success, "inconclusive": st.warning}[level](msg)

def counts_df(dets):
    c = core.count_labels(dets)
    return pd.DataFrame({"class": list(c), "count": list(c.values())}) if c else pd.DataFrame(columns=["class", "count"])

def dets_df(dets):
    return pd.DataFrame([{"label": d["label"], "confidence": d["conf"],
                          "x1": round(d["box"][0]), "y1": round(d["box"][1]),
                          "x2": round(d["box"][2]), "y2": round(d["box"][3])} for d in dets])

# ------------------------------------------------------------------ sidebar
st.sidebar.title("⛑️ Settings")
model_name = st.sidebar.selectbox("Model", list(core.MODELS))
spec = core.MODELS[model_name]
st.sidebar.caption(spec["note"])
is_vlm = spec["type"] == "vlm"
if not is_vlm:
    conf = st.sidebar.slider("Confidence threshold", 0.05, 0.9, 0.40, 0.05)
    imgsz = st.sidebar.select_slider("Inference size", [320, 640, 960, 1280], value=640)
    max_tokens = 0
else:
    conf, imgsz = None, None
    max_tokens = st.sidebar.slider("Max new tokens", 256, 2048, 1024, 128,
                                   help="Too low truncates the JSON; too high is slower.")
    st.sidebar.info("VLM: GPU required, expect 15-60 s per image.")
st.sidebar.markdown("---")
st.sidebar.caption("Internship project - PPE compliance detection for mining")

st.title("PPE Compliance Portal")
st.write("Upload an image or video, pick a model, and download the annotated result. "
         "Use **Compare models** to see the speed / accuracy trade-off on the same input.")

tab_img, tab_vid, tab_cmp, tab_about = st.tabs(["🖼️ Image", "🎬 Video", "⚖️ Compare models", "ℹ️ About"])

# ------------------------------------------------------------------ image tab
with tab_img:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"], key="img")
    if up and st.button("Run detection", type="primary", key="run_img"):
        img = read_upload(up)
        try:
            with st.spinner(f"Running {model_name}..."):
                res = infer(model_name, img, conf, imgsz, max_tokens)
            st.session_state["img_result"] = (img, res, model_name)
        except Exception as e:
            st.error(str(e))
    if "img_result" in st.session_state:
        img, res, used = st.session_state["img_result"]
        out = core.draw_detections(img, res["dets"])
        c1, c2 = st.columns(2)
        c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
        c2.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), caption=f"{used}", use_container_width=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Inference time", f"{res['sec']:.2f} s")
        m2.metric("Detections", len(res["dets"]))
        m3.metric("Model type", core.MODELS[used]["type"].upper())
        show_status(res["dets"])
        st.dataframe(counts_df(res["dets"]), hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Annotated image (PNG)", core.encode_png(out), "ppe_result.png", "image/png")
        if res["dets"]:
            d2.download_button("⬇️ Detections (CSV)", dets_df(res["dets"]).to_csv(index=False), "ppe_detections.csv", "text/csv")
        if res["raw"]:
            with st.expander("Raw VLM output"):
                st.code(res["raw"])

# ------------------------------------------------------------------ video tab
with tab_vid:
    vup = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"], key="vid")
    if is_vlm:
        every_s = st.slider("Analyse one frame every N seconds", 1, 10, 2)
        max_frames = st.slider("Max frames (VLM is slow)", 2, 20, 6)
    else:
        stride = st.slider("Process every Nth frame", 1, 10, 1, help="1 = every frame (best quality, slowest)")
    if vup and st.button("Process video", type="primary", key="run_vid"):
        tmp = Path(tempfile.mkdtemp())
        src = tmp / vup.name
        src.write_bytes(vup.getvalue())
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W, H = int(cap.get(3)), int(cap.get(4))
        bar = st.progress(0.0, text="Starting...")
        rows, t_start = [], time.perf_counter()
        try:
            if not is_vlm:
                raw_out = tmp / "raw.mp4"
                vw = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (W, H))
                i = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if i % stride == 0:
                        res = infer(model_name, frame, conf, imgsz, 0)
                        vw.write(core.draw_detections(frame, res["dets"]))
                        rows.append({"frame": i, "time_s": round(i / fps, 2), "infer_s": round(res["sec"], 4),
                                     **core.count_labels(res["dets"])})
                    i += 1
                    bar.progress(min(i / max(total, 1), 1.0), text=f"Frame {i}/{total}")
                vw.release()
                final = raw_out
                if core.ffmpeg_available():
                    h264 = tmp / "result.mp4"
                    if core.reencode_h264(raw_out, h264):
                        final = h264
                st.session_state["vid_result"] = {"kind": "video", "bytes": final.read_bytes(),
                                                  "df": pd.DataFrame(rows).fillna(0),
                                                  "wall": time.perf_counter() - t_start,
                                                  "playable": final.name == "result.mp4"}
            else:
                frames, names, step, i = [], [], int(fps * every_s), 0
                while len(frames) < max_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ok, frame = cap.read()
                    if not ok:
                        break
                    bar.progress(len(frames) / max_frames, text=f"VLM on frame {i} ({len(frames)+1}/{max_frames})...")
                    res = infer(model_name, frame, None, None, max_tokens)
                    frames.append(core.draw_detections(frame, res["dets"]))
                    names.append(f"frame_{i:05d}.jpg")
                    rows.append({"frame": i, "time_s": round(i / fps, 2), "infer_s": round(res["sec"], 2),
                                 **core.count_labels(res["dets"])})
                    i += max(step, 1)
                st.session_state["vid_result"] = {"kind": "frames", "frames": frames, "names": names,
                                                  "zip": core.frames_to_zip(frames, names),
                                                  "df": pd.DataFrame(rows).fillna(0),
                                                  "wall": time.perf_counter() - t_start}
            bar.progress(1.0, text="Done")
        except Exception as e:
            st.error(str(e))
        finally:
            cap.release()
    r = st.session_state.get("vid_result")
    if r:
        df = r["df"]
        st.metric("Total processing time", f"{r['wall']:.1f} s")
        if r["kind"] == "video":
            if r["playable"]:
                st.video(r["bytes"])
            else:
                st.info("ffmpeg not found, so the preview is disabled. Download the file to watch it.")
            st.download_button("⬇️ Annotated video (MP4)", r["bytes"], "ppe_video_result.mp4", "video/mp4")
        else:
            cols = st.columns(3)
            for k, (f, n) in enumerate(zip(r["frames"], r["names"])):
                cols[k % 3].image(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), caption=n, use_container_width=True)
            st.download_button("⬇️ Annotated frames (ZIP)", r["zip"], "ppe_frames.zip", "application/zip")
        st.subheader("Per-frame counts")
        st.dataframe(df, hide_index=True)
        st.download_button("⬇️ Per-frame log (CSV)", df.to_csv(index=False), "ppe_video_log.csv", "text/csv")
        if "infer_s" in df and len(df):
            st.caption(f"Mean inference time per processed frame: {df['infer_s'].mean():.3f} s")

# ------------------------------------------------------------------ compare tab
with tab_cmp:
    st.write("Run several models on one or more images and compare detections and latency. "
             "YOLO models get an untimed warm-up pass first, so the timings are not inflated by start-up.")
    picks = st.multiselect("Models to compare", list(core.MODELS),
                           default=[m for m in core.MODELS if "YOLO11n" in m or "Qwen" in m])
    cups = st.file_uploader("Upload one or more images", type=["jpg", "jpeg", "png", "bmp", "webp"],
                            accept_multiple_files=True, key="cmp_files")
    cc1, cc2 = st.columns(2)
    ccf = cc1.slider("YOLO confidence", 0.05, 0.9, 0.40, 0.05, key="ccf")
    cimgsz = cc2.select_slider("YOLO inference size", [640, 960, 1280], value=640, key="cimgsz")
    if cups and picks and st.button("Compare", type="primary"):
        warmed, runs = set(), []
        bar = st.progress(0.0, text="Starting...")
        total, done = len(cups) * len(picks), 0
        for up_f in cups:
            img = read_upload(up_f)
            results = []
            for name in picks:
                try:
                    if core.MODELS[name]["type"] == "yolo" and name not in warmed:
                        infer(name, img, ccf, cimgsz, 0)   # untimed warm-up
                        warmed.add(name)
                    results.append((name, infer(name, img, ccf, cimgsz, 1024)))
                except Exception as e:
                    results.append((name, {"error": str(e)}))
                done += 1
                bar.progress(done / total, text=f"{up_f.name} - {name}")
            runs.append((up_f.name, img, results))
        bar.empty()
        st.session_state["cmp_result"] = (runs, cimgsz)
    if "cmp_result" in st.session_state:
        runs, used_sz = st.session_state["cmp_result"]
        table = []
        for k_img, (fname, img, results) in enumerate(runs):
            with st.expander(fname, expanded=(k_img == 0)):
                cols = st.columns(min(3, len(results)))
                for k, (name, res) in enumerate(results):
                    with cols[k % len(cols)]:
                        st.markdown(f"**{name}**")
                        if "error" in res:
                            st.error(res["error"])
                            table.append({"image": fname, "model": name, "yolo_imgsz": used_sz, "time_s": None,
                                          "detections": None, "hardhat": None, "vest": None, "classes": res["error"][:60]})
                            continue
                        st.image(cv2.cvtColor(core.draw_detections(img, res["dets"]), cv2.COLOR_BGR2RGB),
                                 use_container_width=True)
                        st.caption(f"{res['sec']:.2f} s - {len(res['dets'])} detections")
                        c = core.count_labels(res["dets"])
                        table.append({"image": fname, "model": name, "yolo_imgsz": used_sz,
                                      "time_s": round(res["sec"], 3), "detections": len(res["dets"]),
                                      "hardhat": c.get("hardhat", 0), "vest": c.get("vest", 0),
                                      "classes": ", ".join(f"{v}x {kk}" for kk, v in c.items()) or "-"})
        st.subheader("Summary")
        tdf = pd.DataFrame(table)
        st.dataframe(tdf, hide_index=True)
        st.download_button("⬇️ Comparison (CSV)", tdf.to_csv(index=False), "model_comparison.csv", "text/csv")

# ------------------------------------------------------------------ about tab
with tab_about:
    st.markdown("""
**What this portal does** - runs the models developed during the internship on an uploaded image or video and returns a downloadable annotated result.

**Key findings from the experiments**
- YOLO models are fast (~0.04 s/image) and score well on held-out test data (YOLO11n clean: hardhat 77.6, vest 78.9 mAP50), but trained on Roboflow-style images they **missed hardhats and vests on real-world photos and on video** (domain shift).
- The zero-shot VLM (Qwen3-VL-2B) detected hardhats and visible vests on the same real-world images without any training, but is **~400x slower**, needs a GPU, can loop or truncate, and its boxes are less precise.
- Trade-off: speed vs. robustness. A practical design is YOLO for real-time screening with a VLM as a second-stage verifier.

**Limitations** - the "no_*" violation classes are not validated on real violation images; "No PPE detected" is shown as *inconclusive* rather than as a violation for that reason. This is a research prototype, not a certified safety system.
""")
    st.dataframe(pd.DataFrame([{"model": k, "type": v["type"], "weights": v["path"],
                                "found": Path(v["path"]).exists() if v["type"] == "yolo" else "downloaded on first use"}
                               for k, v in core.MODELS.items()]), hide_index=True)
