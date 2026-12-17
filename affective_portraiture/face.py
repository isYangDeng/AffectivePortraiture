"""Shared local face detection for identity and attribute conditioning."""

import os
from pathlib import Path

import cv2
import numpy as np

ANTELOPE_DIR = Path("InfiniteYou/supports/insightface/models/antelopev2")


def detect_largest_face(portrait, detector_weights):
    """Return the BGR portrait and the largest face at the first successful scale."""
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    import onnxruntime
    from insightface.app.common import Face
    from insightface.model_zoo import get_model

    onnxruntime.set_default_logger_severity(3)
    bgr = cv2.cvtColor(np.asarray(portrait), cv2.COLOR_RGB2BGR)
    detector = get_model(str(detector_weights), providers=["CPUExecutionProvider"])
    detector.prepare(ctx_id=0, det_thresh=0.5)
    for size in (640, 320, 160):
        boxes, landmarks = detector.detect(bgr, input_size=(size, size))
        if len(boxes):
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            largest = areas.argsort(kind="stable")[-1]
            return bgr, Face(bbox=boxes[largest, :4], kps=landmarks[largest])
    raise ValueError("No face detected in the reference portrait.")
