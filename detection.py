"""
Detection module for the Visual Vocabulary Learning Assistant.

This module isolates all computer-vision specific code:
- Loading the YOLOv8 model
- Running inference on a single image frame
- Drawing bounding boxes and labels
"""

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


def load_model(model_path: str = "yolov8n.pt") -> YOLO:
    """
    Load a pretrained YOLOv8 model.

    Parameters
    ----------
    model_path:
        Path or model name for a YOLOv8 checkpoint.
        For this MVP we use the small COCO-pretrained model: "yolov8n.pt".
    """
    return YOLO(model_path)


def run_detection(
    frame_bgr: np.ndarray,
    model: YOLO,
    conf_threshold: float = 0.40,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Run object detection on a single frame.

    Parameters
    ----------
    frame_bgr:
        Input image as a NumPy array in BGR format (as used by OpenCV).
    model:
        A loaded YOLOv8 model.
    conf_threshold:
        Minimum confidence to keep a detection.

    Returns
    -------
    annotated_frame_bgr:
        Copy of the input frame with bounding boxes and labels drawn.
    detections:
        List of detection dictionaries with:
        - label: COCO class name (string)
        - confidence: float in [0, 1]
        - bbox: (x1, y1, x2, y2) integer pixel coordinates
    """
    # Run the model; results[0] contains detections for this single image
    results = model(frame_bgr)[0]

    annotated = frame_bgr.copy()
    detections: List[Dict[str, Any]] = []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])

        if conf < conf_threshold:
            continue

        label = results.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections.append(
            {
                "label": label,
                "confidence": conf,
                "bbox": (x1, y1, x2, y2),
            }
        )

        # Draw a simple rectangle and label for visual feedback
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"{label} {conf:.2f}",
            (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return annotated, detections

