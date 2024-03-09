# Attribution

This project was developed as a local OpenCV learning experiment for Rubik's Cube sticker detection. It references or was inspired by the following sources:

## OpenCV Square Detector

- Source: https://github.com/opencv/opencv/blob/4.x/samples/cpp/squares.cpp
- Usage in this project: `refer.cpp`, `refer2.cpp`, `refer_copy.py`, and `refer_copy2.py` are reference/translation experiments based on the square-detection approach: Canny edges, contours, polygon approximation, convexity checks, and angle filtering.

## Qbr

- Source: https://github.com/kkoomen/qbr
- Description: webcam-based 3x3x3 Rubik's Cube solver in Python 3 and OpenCV.
- License: MIT License.
- Local status: the local `qbr/` directory was used as a reference and is not committed in this repository.

## data-stuffs

- Source: https://github.com/mrakelinggar/data-stuffs
- Description: collection of short data/data-science projects.
- License: GPLv3 in the local copy.
- Local status: the local `data-stuffs/` directory is unrelated to the cube prototype and is not committed in this repository.

## Local Work

The top-level Python scripts are local experiments around February-March 2024. The most complete prototype is `test8.py`, which combines a webcam guide box, contour filtering, and simple cube-sticker color classification.
