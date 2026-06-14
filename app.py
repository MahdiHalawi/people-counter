import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import tempfile
import os

st.set_page_config(page_title="People Counter", page_icon="🚶")

st.title("🚶 People Counter")
st.write("Upload a video and AI will count unique people using YOLOv8 + DeepSORT")

# Load model
@st.cache_resource
def load_model():
    return YOLO('yolov8s.pt')

model = load_model()

# File uploader
uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save uploaded video temporarily
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    if st.button("🔍 Start Counting"):
        # Initialize DeepSORT
        tracker = DeepSort(
            max_age=30,
            n_init=3,
            nn_budget=100,
            embedder='mobilenet'
        )

        unique_ids = set()
        total_count = 0

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # UI elements
        progress_bar = st.progress(0)
        count_display = st.empty()
        frame_display = st.empty()

        frame_num = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1

            # Update progress
            progress = frame_num / total_frames
            progress_bar.progress(progress)

            # YOLO detection
            results = model(frame, classes=[0],
                          verbose=False, conf=0.3)

            # Prepare for DeepSORT
            detections = []
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    w = x2 - x1
                    h = y2 - y1
                    detections.append(([x1, y1, w, h],
                                      conf, 'person'))

            # Update tracker
            tracks = tracker.update_tracks(
                detections, frame=frame)

            # Process tracks
            for track in tracks:
                if not track.is_confirmed():
                    continue

                track_id = track.track_id
                ltrb = track.to_ltrb()
                x1, y1, x2, y2 = map(int, ltrb)

                if track_id not in unique_ids:
                    unique_ids.add(track_id)
                    total_count += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2),
                             (0, 255, 0), 2)
                cv2.putText(frame, f'ID:{track_id}',
                           (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX,
                           0.6, (0, 255, 0), 2)

            # Show count on frame
            cv2.putText(frame, f'People: {total_count}',
                       (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       1.5, (0, 255, 0), 3)

            # Display every 10th frame to keep UI fast
            if frame_num % 10 == 0:
                frame_rgb = cv2.cvtColor(frame,
                                        cv2.COLOR_BGR2RGB)
                frame_display.image(frame_rgb,
                                   use_column_width=True)
                count_display.metric("People Counted",
                                    total_count)

        cap.release()
        try:
            os.unlink(video_path)
        except PermissionError:
            pass 

        # Final results
        st.success(f"✅ Done! Total unique people: {total_count}")
        st.metric("Final Count", total_count)