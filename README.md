---
title: Lipstick Shade Finder
emoji: 💄
colorFrom: pink
colorTo: red
sdk: gradio
sdk_version: "4.0.0"
app_file: app.py
pinned: false
---

# 💄 Lipstick Shade Finder

Upload any photo — detect the lip colour and find matching lipsticks you can actually buy.

**[Try the live demo →](https://huggingface.co/spaces/mahira13/lipstick-shade-finder)**

---

## The Problem

You see someone wearing a perfect lipstick shade in a photo — but you have no idea what it is or where to buy it. Describing colours to a shop assistant never works. Scrolling through hundreds of swatches takes forever.

This tool solves that: upload the photo, get the hex code, and see real matching products with buy links.

---

## How It Works

```
Photo upload
    │
    ▼
① Lip Detection — MediaPipe Face Mesh (478-point landmarks)
    → Identifies lip contour precisely, no C++ compilation needed
    │
    ▼  
② Colour Extraction — K-Means clustering (pure NumPy)
    → Masks out background, finds dominant lip colour
    │
    ▼
③ Shade Matching — CIELAB Delta-E colour distance
    → Compares against 60+ real products in perceptual colour space
    → Much more accurate than simple RGB distance
    │
    ▼
④ Results — Brand, product name, shade, similarity rating + buy link
```

---

## Brands Covered

MAC · NARS · Charlotte Tilbury · Maybelline · Fenty Beauty ·
NYX · L'Oréal · Huda Beauty · Rare Beauty · Dior · Chanel

---

## Run Locally

```bash
git clone https://github.com/mahira13/lipstick-shade-finder
cd lipstick-shade-finder
pip install -r requirements.txt
python app.py
# Open http://localhost:7860
```

No model file to download — MediaPipe is pre-compiled and installs with pip.

---

## Project Structure

```
app.py              # Gradio UI — upload → detect → recommend
lip_detector.py     # MediaPipe face mesh → lip region extraction
color_analyzer.py   # K-Means colour extraction + Delta-E matching
requirements.txt    # mediapipe, gradio, opencv-headless, numpy, Pillow
```

---

## Origin Story

This started as a messy Python experiment in 2020 during COVID lockdown —
original version used dlib (needed C++ compilation), scraped Google for
recommendations (broke constantly), and had hardcoded paths like
`/home/mahira/Documents/PROJECTS/...`.

Rebuilt in 2026: MediaPipe replaces dlib (zero compilation),
proper colour science replaces web scraping,
clean class structure replaces global scripts.

---

## Tech Stack

MediaPipe · OpenCV · NumPy · Gradio · CIELAB colour science

---

**Mahira Ahmad** — Flutter developer with a side interest in computer vision & AI.
[LinkedIn](https://linkedin.com/in/mahira-ahmad-869953133) · [GitHub](https://github.com/mahira13)
