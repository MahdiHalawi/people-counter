"""
import cv2
import numpy as np
from ultralytics import YOLO
import time

# Initialize model
model = YOLO('yolov8s.pt')

# Counters
count_in = 0
count_out = 0
tracked_ids = {}
cooldown = {}

# Open webcam
cap = cv2.VideoCapture('people_walking_street.mp4')

ret, frame = cap.read()
frame_height, frame_width = frame.shape[:2]

# Counting line in middle
line_y = frame_height // 2

print(f"Frame: {frame_width}x{frame_height}")
print(f"Line at y={line_y}")
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLOv8 built-in tracking
    results = model.track(
        frame,
        classes=[0],      # only people
        persist=True,     # keep IDs across frames
        verbose=False,    
        tracker="bytetrack.yaml",  # better tracker
        conf=0.3,                  # lower threshold = more detections
        iou=0.5
    )

    # Draw counting line
    cv2.line(frame,
             (0, line_y),
             (frame_width, line_y),
             (0, 255, 255), 2)

    # Process detections
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)
            center_y = (y1 + y2) // 2

            # Draw box and ID
            cv2.rectangle(frame, (x1, y1), (x2, y2),
                         (0, 255, 0), 2)
            cv2.putText(frame, f'ID:{track_id}',
                       (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, (0, 255, 0), 2)

            # Counting logic
            if track_id not in tracked_ids:
                tracked_ids[track_id] = center_y
            else:
                prev_y = tracked_ids[track_id]

                if prev_y < line_y and center_y >= line_y:
                    if abs(center_y - prev_y) > 15:
                        last_count = cooldown.get(track_id, 0)
                        if time.time() - last_count > 2:  # 2 second cooldown
                            count_out += 1
                            cooldown[track_id] = time.time()

                elif prev_y > line_y and center_y <= line_y:
                    if abs(center_y - prev_y) > 15:
                        last_count = cooldown.get(track_id, 0)
                        if time.time() - last_count > 2:  # 2 second cooldown
                            count_in += 1
                            cooldown[track_id] = time.time()
                tracked_ids[track_id] = center_y

    # Display counts
    cv2.putText(frame, f'IN: {count_in}',
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (0, 255, 0), 3)
    cv2.putText(frame, f'OUT: {count_out}',
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (0, 0, 255), 3)
    cv2.putText(frame, f'Total: {count_in - count_out}',
                (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (255, 255, 0), 3)

    cv2.imshow('People Counter', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Final — IN: {count_in} | OUT: {count_out}")

"""
"""
import cv2
from ultralytics import YOLO

# Initialize model
model = YOLO('yolov8m.pt')

# Unique people counter
unique_ids = set()  # stores all IDs we've ever seen
total_count = 0

# Open video
cap = cv2.VideoCapture('people_walking_street.mp4')

print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Track people
    results = model.track(
        frame,
        classes=[0],
        persist=True,
        verbose=False,
        tracker="bytetrack.yaml",
        conf=0.3,
        iou=0.3
    )

    # Process detections
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)

            # If new ID → count them
            if track_id not in unique_ids:
                unique_ids.add(track_id)
                total_count += 1

            # Draw box and ID
            cv2.rectangle(frame, (x1, y1), (x2, y2),
                         (0, 255, 0), 2)
            cv2.putText(frame, f'ID:{track_id}',
                       (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, (0, 255, 0), 2)

    # Display count
    cv2.putText(frame, f'People Count: {total_count}',
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (0, 255, 0), 3)

    cv2.imshow('People Counter', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Total unique people detected: {total_count}")

"""

import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time

# Initialize
model = YOLO('yolov8s.pt')
tracker = DeepSort(
    max_age=30,
    n_init=3,           # confirmations before tracking
    nn_budget=100,      # appearance memory size
    embedder='mobilenet' # appearance model
)

# Counters
unique_ids = set()
total_count = 0

# Open video
cap = cv2.VideoCapture('people_walking_street.mp4')

ret, frame = cap.read()
frame_height, frame_width = frame.shape[:2]
line_y = frame_height // 2

print(f"Frame: {frame_width}x{frame_height}")
print(f"Line at y={line_y}")
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO detection
    results = model(frame, classes=[0], verbose=False, conf=0.3)

    # Prepare for DeepSORT
    detections = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            w = x2 - x1
            h = y2 - y1
            detections.append(([x1, y1, w, h], conf, 'person'))

    # Update DeepSORT
    tracks = tracker.update_tracks(detections, frame=frame)

    # Draw line
    cv2.line(frame,
             (0, line_y),
             (frame_width, line_y),
             (0, 255, 255), 2)

    # Process tracks
    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        ltrb = track.to_ltrb()
        x1, y1, x2, y2 = map(int, ltrb)

        # Count unique people
        if track_id not in unique_ids:
            unique_ids.add(track_id)
            total_count += 1

        # Draw box and ID
        cv2.rectangle(frame, (x1, y1), (x2, y2),
                     (0, 255, 0), 2)
        cv2.putText(frame, f'ID:{track_id}',
                   (x1, y1-10),
                   cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (0, 255, 0), 2)

    # Display count
    cv2.putText(frame, f'People: {total_count}',
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (0, 255, 0), 3)

    cv2.imshow('People Counter', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Total unique people: {total_count}")