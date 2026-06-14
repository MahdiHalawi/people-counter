# 🚶 People Counter — YOLOv8 + DeepSORT

An intelligent people counting system that detects and tracks
individuals in video footage using computer vision.

## 🔍 Project Overview

This project evolved through 3 iterations, each solving
problems discovered in the previous version. This progression
shows real engineering thinking — not just copying code.

---

## 🧪 Evolution of Approaches

### Version 1 — YOLOv8 ByteTrack + Line Crossing
**Approach:** Detect people, track with ByteTrack, count
line crossings with cooldown timer.

**Results:** IN: 168 | OUT: 225

**Problems discovered:**
- Same person counted multiple times when occluded
- ID switching when people overlap
- Negative totals due to direction confusion

**Key learning:** ByteTrack has no appearance memory —
it only uses position, so occlusion causes ID switching.

---

### Version 2 — Unique ID Counting
**Approach:** Instead of counting line crossings, count
each unique ID exactly once.

**Results:** 882 unique people detected

**Problems discovered:**
- Still overcounting due to ID switching
- Two people side by side detected as one
- Same person reappears with new ID after occlusion

**Key learning:** Without appearance features, any tracker
will reassign IDs after occlusion — leading to overcounting.

---

### Version 3 — YOLOv8 + DeepSORT + MobileNet Re-ID ✅
**Approach:** Use DeepSORT with MobileNet appearance
embeddings to recognize people by how they look,
not just where they are.

**Results:** 683 unique people detected

**Why better:**
- MobileNet extracts visual features per person
- Same person reappears → appearance matched → same ID
- n_init=3 prevents false detections
- Significantly reduced overcounting

**Remaining challenges:**
- Heavy occlusion still causes some ID switching
- Side-by-side walking still merges detections
- Overhead camera would eliminate most issues

---

## 🧠 Key Concepts Learned

| Concept | What It Means |
|---------|--------------|
| Object Tracking | Assigning consistent IDs across frames |
| ByteTrack | Position-based tracking, fast but no Re-ID |
| DeepSORT | Position + appearance tracking |
| Re-ID | Recognizing same person after disappearing |
| Occlusion | Person hidden behind another → ID lost |
| n_init | Frames needed before confirming a track |

## 🛠️ Tech Stack
- YOLOv8s — people detection
- DeepSORT — multi-object tracking
- MobileNet — appearance feature extraction
- OpenCV — video processing

## 🚀 How To Run

```bash
pip install ultralytics deep-sort-realtime opencv-python
python counter.py
```

## ⚠️ Known Limitations
- Overcounting when people occlude each other
- Best results with overhead camera angle
- Side-by-side walking sometimes merges detections

## 👤 Mahdi Halawi
- [LinkedIn](https://www.linkedin.com/in/mahdi-halawi-31a8693a9/)
- [GitHub](https://github.com/MahdiHalawi)