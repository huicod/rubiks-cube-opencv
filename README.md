# Rubik's Cube OpenCV Experiments

This repository contains a set of OpenCV experiments for detecting Rubik's Cube stickers from images and a webcam feed. The work evolved from basic camera capture, to contour detection inside a guide box, to color classification for detected cube stickers.

Originally developed around February-March 2024 and imported later as a standalone archive.

## What is included

- `test.py` to `test8.py`: incremental webcam experiments for guide-box drawing, edge detection, contour extraction, and sticker color detection.
- `test8.py`: the most complete prototype. It detects square-like sticker contours inside a guide box and classifies sticker colors with simple BGR/HSV distance heuristics.
- `refer_copy.py` and `refer_copy2.py`: Python ports/experiments based on square-detection reference code.
- `refer.cpp` and `refer2.cpp`: C++ square-detection references used while prototyping.
- `2stickies.jpg`, `manyStickies.jpg`, and `easy.png`: local sample images used for square/sticker detection tests.

The bundled reference directories `qbr/` and `data-stuffs/` are intentionally not committed. Their sources are recorded in `ATTRIBUTION.md`.

## Requirements

```bash
pip install -r requirements.txt
```

The scripts require a working camera for the webcam demos.

## Usage

Run the most complete prototype:

```bash
python test8.py
```

Run the offline square-detection reference port on sample images:

```bash
python refer_copy.py
```

Press `q` to quit webcam scripts. Some exploratory scripts open multiple OpenCV debug windows.

## Project Notes

This is a prototype/learning project, not a full cube solver. It focuses on visual detection of cube stickers and simple color classification. The code does not use a neural network in this directory; the ML Rubik's Cube experiments were kept separately.

## References

See `ATTRIBUTION.md` for reference projects, licenses, and source notes.
