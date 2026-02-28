# Industrial Bag Counter & Worker Tracker 🏗️📦

An automated Computer Vision solution designed to track warehouse workers and count industrial sacks/bags in real-time. Built using **YOLOv8** for state-of-the-art object detection and **ByteTrack** for robust multi-object tracking.

## 📋 Project Overview
In industrial logistics, manual counting of inventory being moved is prone to human error. This project provides an automated pipeline to:
1. **Detect** workers and the bags they carry.
2. **Track** unique IDs for each entity to prevent double-counting (even during overlaps/occlusions).
3. **Count** inventory as it passes through a designated "Line Zone" (Entry/Exit threshold).

## 🚀 Technical Stack
* **Python 3.11+**
* **YOLOv8 (Ultralytics):** Real-time object detection.
* **Supervision:** Comprehensive library for tracking and counting logic.
* **OpenCV:** High-performance video frame processing.
* **UV:** High-performance Python package and environment manager.

## 🛠️ Project Structure
```text
industrial-bag-counter/
├── data/
│   ├── input/           # Raw scenario video clips
│   └── output/          # Processed videos with tracking and counts
├── main.py              # Main execution script (Multi-scenario support)
├── requirements.txt     # Project dependencies
└── README.md            # Documentation