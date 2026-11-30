# Drawing Recognizer (WIP)

A beginner-friendly computer vision project built with PyTorch to recognize handwritten digits and custom sketches using a Convolutional Neural Network (CNN). Designed to train efficiently on a standard CPU.

## Current Status: Work in Progress
- [x] Set up Python virtual environment and CPU-only PyTorch pipeline
- [x] Build MNIST dataset loader and tensor preprocessing (`loading.py`)
- [ ] Implement baseline CNN architecture (`cnn.py`)
- [ ] Write training and validation loop (`train.py`)
- [ ] Expand from MNIST digits to custom doodle categories (Quick, Draw!)
- [ ] Build an interactive browser sketchpad for live inference

## Project Structure
* `loading.py` — Downloads the MNIST dataset, converts grayscale images into normalized tensors (`[1, 28, 28]`), and wraps them in PyTorch `DataLoader` batches.
* `cnn.py` — Defines `DrawingCNN`, a lightweight 2-block Convolutional Neural Network (`Conv2d` + `ReLU` + `MaxPool2d`) outputting class scores across 10 digits.
