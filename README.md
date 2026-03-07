# Industrial Bag Counter & Warehouse Dashboard 🏗️📦

An automated Computer Vision solution and Web Dashboard designed to track warehouse workers, count industrial sacks/bags in real-time, and monitor facility parameters. Built using **YOLOv8**, **ByteTrack**, and **Streamlit**.

## 📋 Project Overview
In industrial logistics, manual counting of inventory being moved is prone to human error. This project provides an automated pipeline to:
1. **Detect & Track:** Identify workers and bags, maintaining unique IDs to prevent double-counting even during overlaps/occlusions.
2. **Directional Counting:** Accurately separate inventory into **Loading (Bags In)** and **Unloading (Bags Out)** metrics using vector-based line-crossing logic.
3. **Centralized Monitoring:** Display real-time video inference alongside critical IoT facility parameters (Temperature, Humidity, Gas Levels, Gate Status) via a unified web dashboard.

## 🚀 Technical Stack
* **Python 3.11+**
* **YOLOv8 (Ultralytics):** Real-time object detection.
* **Supervision:** Comprehensive library for tracking and counting logic.
* **Streamlit:** Fast, responsive web framework for the dashboard UI.
* **OpenCV:** High-performance video frame processing.
* **UV:** High-performance Python package and environment manager.

## ⚙️ Edge Device Optimization (NVIDIA Jetson)
*Note on Hardware Constraints:* While this prototype utilizes standard YOLOv8n, deployment on edge devices like the NVIDIA Jetson Nano can experience frame jitter. For production deployment during the internship, the inference pipeline will be heavily optimized by:
* Exporting weights to **TensorRT (`.engine`)** for hardware acceleration.
* Utilizing lower-precision quantization (FP16/INT8).
* Falling back to lighter architectures (YOLOv5n or YOLOv4-tiny) if required to maintain a strict 30+ FPS real-time threshold.

## 🛠️ Project Structure
```text
industrial-bag-counter/
├── data/
│   ├── input/           # Raw scenario video clips (Scenarios 1, 2, 3)
│   └── output/          # Processed videos with tracking and counts
├── app.py               # Streamlit Dashboard application
├── main.py              # CLI execution script (Multi-scenario processing)
├── requirements.txt     # Project dependencies
└── README.md            # Documentation