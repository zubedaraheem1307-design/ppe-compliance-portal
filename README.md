# PPE Compliance Portal

Streamlit web app for PPE (hardhat / vest) detection in images and video.
Choose a model, upload an image or video, and download the annotated result and a CSV.

Models (YOLO weights in `models/`): YOLOv8n v1 to v4, YOLO11n (clean split).
Qwen3-VL-2B (zero-shot VLM) is also in the dropdown but needs a GPU, so it only runs on a GPU machine (for example Colab).

Run locally:
```
pip install -r requirements.txt
streamlit run app.py
```
Internship project: PPE compliance detection for mining environments.
