# PPE Compliance Portal

Detection of personal protective equipment (PPE) on workers, built as an internship project on **Mine Worker PPE Compliance Detection**. The repository contains trained YOLO models and a Streamlit web portal where you can upload an image or video, choose a model, and download the annotated result.

- **Live portal:** https://ppe-compliance-app-4dvaa4k8qdagattgvspwof.streamlit.app/
- **Demo video:** https://drive.google.com/file/d/1JPKR12b7tt91IVnDDaEQbVpCoA3iRBrS/view?usp=sharing

**Author:** Zubeda Raheem, Internee at AI Tech NCP

**Supervisor:** Miss Kainat

## What it does

- Detects hardhats, safety vests, gloves and boots, and the "missing PPE" classes (`no_hardhat`, `no_vest`, `no_glove`) in images and video.
- Lets you choose between several models from a dropdown and compare them on the same images (speed and detections).
- Provides downloads: the annotated image or video, and CSV files of the detections or per-frame counts.
- Includes an optional zero-shot vision-language model (Qwen3-VL-2B) for comparison. It needs a GPU, so it does not run on the free online version.

## Portal tabs

| Tab | Purpose |
|---|---|
| Image | Upload one image, run a model, view and download the annotated result and a detections CSV |
| Video | Process a video frame by frame with a YOLO model (adjustable frame stride and inference size); download the annotated MP4 and a per-frame CSV |
| Compare models | Run several models on one or many images with a chosen inference size and download one combined CSV |
| About | Summary of findings and a check that the weight files are present |

The compliance status shown by the portal is "violation" if a `no_*` class is detected, "ok" if a hardhat or vest is found, and "inconclusive" if nothing is found (a missed detection is not evidence that PPE is absent).

## Models

All YOLO weights are in the repository root.

| Model | File | Notes |
|---|---|---|
| YOLOv8n v1 | `ppe_best_v1.pt` | Baseline trained on dataset 1 only; own class names (left/right glove and boot) |
| YOLOv8n v2 | `ppe_best_v2.pt` | Two merged datasets |
| YOLOv8n v3 | `ppe_v3_final.pt` | Four merged datasets; biased towards the boot class |
| YOLOv8n v4 | `ppe_v4_final.pt` | Rebalanced version of v3 |
| YOLO11n clean | `ppe_yolo11_clean_best.pt` | Trained on a leakage-free split; most trustworthy test score |
| Qwen3-VL-2B | downloaded from Hugging Face | Zero-shot, needs a GPU |

Unified classes: `hardhat`, `no_hardhat`, `vest`, `no_vest`, `glove`, `boot`, `no_glove`.

## Key results

**Held-out test set** (YOLO11n clean, leakage-free split, 1,181 images): precision 81.34%, recall 64.63%, mAP@50 72.46%, mAP@50-95 44.93%. Scores of v1 to v4 were probably inflated by train/test leakage found later.

**Six new real-world images** (counts judged by eye; times on a Colab T4 GPU):

| Model | Hardhats found (of 14) | Vests found (of 6) | Median time per image |
|---|---|---|---|
| Qwen3-VL-2B | 14 | 6 | 17.5 s |
| YOLOv8n v1 | 9 (10 at 1280 px) | 5 (6 at 1280 px) | 0.015 s |
| YOLOv8n v2 | 9 | 5 | 0.013 s |
| YOLOv8n v3 | 0 | 0 | 0.011 s |
| YOLOv8n v4 | 0 | 0 | 0.011 s |
| YOLO11n clean | 0 | 0 | 0.032 s |

Main findings:
- Test accuracy did not predict real-world performance: YOLO11n scored well on its test set but found no hardhat or vest on the six new images.
- The zero-shot vision-language model was the most robust but about 1,000 times slower than YOLO, and it still made labelling errors.
- Higher inference resolution helped little on photos but a lot on small, distant workers in video (hardhats found in 51 of 51 frames at 1280 px versus 7 of 51 at 640 px, at about one third of the speed).
- Several YOLO models raised false `no_vest` alarms on workers who were wearing vests.

## Repository structure

```
app.py              Streamlit user interface
core.py             Model registry, YOLO and VLM inference, drawing, compliance rule
test_core.py        Unit tests for the non-interface logic
requirements.txt    Python dependencies (CPU-only PyTorch)
packages.txt        System package (ffmpeg) for the online deployment
*.pt                Trained YOLO weights
```

## Run locally

Python 3.11 is recommended.

```
pip install -r requirements.txt
python test_core.py
streamlit run app.py
```

Then open http://localhost:8501. The YOLO models run on a CPU.

## Run the VLM (GPU required)

Qwen3-VL-2B needs an NVIDIA GPU, for example a Colab T4:

```
pip install transformers accelerate
streamlit run app.py
```

The first run downloads the model (about 4 GB). Without a GPU, the portal shows a message instead of running it.

## Limitations

- No open dataset targets underground mining; all training data is general construction or industrial imagery.
- The real-world comparison used six images, counted by eye, without box-level (IoU) evaluation. None of them clearly shows missing PPE, so the violation classes are untested.
- Video was tested on two clips only. The Video and Compare tabs were not tested on the free online version, which has no GPU and may be slow for long videos.
- This is a research prototype, not a certified safety system.

## Future work

- A two-stage pipeline: YOLO for fast screening and the VLM to verify uncertain detections.
- A labelled set of real mining images, including workers with missing PPE, for proper evaluation and training.
- Edge deployment on a Raspberry Pi with an exported (ONNX or NCNN) YOLO model.
