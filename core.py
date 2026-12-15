"""Inference core for the PPE portal. No Streamlit imports, so it can be tested alone."""
import io, json, re, shutil, subprocess, tempfile, time, zipfile
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- model registry
# Edit paths/notes to match the weights you copy into ./models
MODELS = {
    "YOLOv8n  v1 (baseline, dataset 1)":   {"type": "yolo", "path": "ppe_best_v1.pt",
        "note": "First baseline. Small single dataset, weakest generalisation."},
    "YOLOv8n  v2 (merged datasets)":       {"type": "yolo", "path": "ppe_best_v2.pt",
        "note": "Merged 7-class schema, before rebalancing."},
    "YOLOv8n  v3 (merged, biased)":        {"type": "yolo", "path": "ppe_v3_final.pt",
        "note": "Boot-dominated data caused class bias."},
    "YOLOv8n  v4 (rebalanced)":            {"type": "yolo", "path": "ppe_v4_final.pt",
        "note": "Boot class undersampled to 35%."},
    "YOLO11n  clean (leak-free split)":    {"type": "yolo", "path": "ppe_yolo11_clean_best.pt",
        "note": "Group-based split, honest test mAP: hardhat 77.6, vest 78.9. Fails on real-world photos/video (domain shift)."},
    "Qwen3-VL-2B (zero-shot VLM)":         {"type": "vlm", "path": "Qwen/Qwen3-VL-2B-Instruct",
        "note": "No training. Finds hardhats/vests in real photos but is ~15-60 s per image, needs a GPU, boxes are loose."},
}

CLASSES = ["hardhat", "no_hardhat", "vest", "no_vest", "glove", "boot", "no_glove"]
VIOLATIONS = {"no_hardhat", "no_vest", "no_glove"}
COLORS = {  # BGR
    "hardhat": (80, 200, 60), "no_hardhat": (40, 40, 230),
    "vest": (0, 190, 255), "no_vest": (30, 60, 200),
    "glove": (220, 160, 40), "no_glove": (150, 60, 200), "boot": (200, 120, 60),
}

def color_for(label):
    if label in COLORS:
        return COLORS[label]
    h = abs(hash(label))
    return (60 + h % 160, 60 + (h // 7) % 160, 60 + (h // 49) % 160)

# ---------------------------------------------------------------- drawing / summaries
def draw_detections(img_bgr, dets):
    out = img_bgr.copy()
    th = max(2, round(min(out.shape[:2]) / 300))
    fs = max(0.45, min(out.shape[:2]) / 900)
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        c = color_for(d["label"])
        cv2.rectangle(out, (x1, y1), (x2, y2), c, th)
        txt = d["label"] if d.get("conf") is None else f'{d["label"]} {d["conf"]:.2f}'
        (tw, tht), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = max(y1, tht + bl + 2)
        cv2.rectangle(out, (x1, ty - tht - bl - 2), (x1 + tw + 4, ty), c, -1)
        cv2.putText(out, txt, (x1 + 2, ty - bl), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return out

def count_labels(dets):
    counts = {}
    for d in dets:
        counts[d["label"]] = counts.get(d["label"], 0) + 1
    return counts

def compliance_status(dets):
    """Returns (level, message). level in {'violation','ok','inconclusive'}."""
    c = count_labels(dets)
    bad = {k: v for k, v in c.items() if k in VIOLATIONS}
    if bad:
        return "violation", "Possible violation: " + ", ".join(f"{v}x {k}" for k, v in bad.items())
    if c.get("hardhat") or c.get("vest"):
        return "ok", "PPE detected and no violation class fired."
    return "inconclusive", ("No hardhat/vest found. This can mean none is present OR the model "
                            "missed them (domain shift). Treat as inconclusive.")

# ---------------------------------------------------------------- YOLO
def ensure_weights(path):
    """Use the local file if present; otherwise download it from Google Drive (ids in weights_ids.json)."""
    p = Path(path)
    if p.exists():
        return str(p)
    ids_file = Path(__file__).with_name("weights_ids.json")
    ids = json.loads(ids_file.read_text()) if ids_file.exists() else {}
    fid = ids.get(p.name, "")
    if not fid or fid.startswith("PASTE"):
        raise FileNotFoundError(f"Weights not found: {path}. Put the .pt file in models/ or add its Google Drive id to weights_ids.json.")
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        import gdown
        gdown.download(id=fid, output=str(p), quiet=True)
    except Exception as e:
        raise RuntimeError(f"Could not download {p.name} from Google Drive: {e}")
    if not p.exists() or p.stat().st_size < 1_000_000:
        p.unlink(missing_ok=True)
        raise RuntimeError(f"Download of {p.name} failed. Check that its Drive link is shared as 'Anyone with the link'.")
    return str(p)

def load_yolo(path):
    from ultralytics import YOLO
    return YOLO(ensure_weights(path))

def run_yolo(model, img_bgr, conf=0.4, imgsz=640):
    t0 = time.perf_counter()
    r = model.predict(img_bgr, conf=conf, imgsz=imgsz, verbose=False)[0]
    dt = time.perf_counter() - t0
    dets = []
    for b in r.boxes:
        dets.append({"label": model.names[int(b.cls)], "conf": float(b.conf), "box": [float(v) for v in b.xyxy[0]]})
    return dets, dt

# ---------------------------------------------------------------- VLM
BOX_PROMPT = """You are a mine safety inspector. Find every worker's safety items in the image.
Return ONLY a JSON list. Each item: {"bbox_2d": [x1, y1, x2, y2], "label": L}
where L is one of: hardhat, no_hardhat, vest, no_vest, glove, boot, no_glove.
Use no_hardhat for a visible head without a helmet, and no_vest for a torso without a high-visibility vest.
If nothing is visible, return []."""

_PAT = re.compile(r'\{\s*"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]\s*,\s*"label"\s*:\s*"([^"]+)"\s*\}')

def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def parse_vlm(text, W, H, thr=0.7):
    """Tolerant parse (survives truncated output), rescale 0-1000 -> pixels, dedupe looping boxes."""
    dets = []
    for x1, y1, x2, y2, lab in _PAT.findall(text):
        box = [float(x1) * W / 1000, float(y1) * H / 1000, float(x2) * W / 1000, float(y2) * H / 1000]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if any(d["label"] == lab and iou(d["box"], box) > thr for d in dets):
            continue
        dets.append({"label": lab, "conf": None, "box": box})
    return dets

def load_vlm(model_id):
    try:
        import torch
        has_gpu = torch.cuda.is_available()
    except ImportError:
        has_gpu = False
    if not has_gpu:
        raise RuntimeError("Qwen3-VL needs a GPU (CUDA). This server has none; run the portal on Colab (T4) to use this model.")
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    vlm = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype="auto", device_map="auto")
    return vlm, AutoProcessor.from_pretrained(model_id)

def run_vlm(bundle, img_bgr, max_new_tokens=1024):
    from PIL import Image
    vlm, proc = bundle
    H, W = img_bgr.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    msgs = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": BOX_PROMPT}]}]
    inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                      return_dict=True, return_tensors="pt").to(vlm.device)
    t0 = time.perf_counter()
    out = vlm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05)
    dt = time.perf_counter() - t0
    text = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return parse_vlm(text, W, H), dt, text

# ---------------------------------------------------------------- video helpers
def ffmpeg_available():
    return shutil.which("ffmpeg") is not None

def reencode_h264(src, dst):
    """mp4v is not playable in browsers; re-encode to H.264 when ffmpeg exists."""
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p", str(dst)], capture_output=True)
    return r.returncode == 0

def frames_to_zip(frames_bgr, names):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f, n in zip(frames_bgr, names):
            ok, enc = cv2.imencode(".jpg", f)
            if ok:
                z.writestr(n, enc.tobytes())
    return buf.getvalue()

def encode_png(img_bgr):
    return cv2.imencode(".png", img_bgr)[1].tobytes()
