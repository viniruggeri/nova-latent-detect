"""
Face detection using OpenCV Haar Cascade.
"""

import cv2
import numpy as np


class FaceDetector:

    def __init__(self, min_confidence: float = 0.5, model_selection: int = 0):
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        if self._cascade.empty():
            raise RuntimeError("Failed to load Haar Cascade")

    def detect(self, frame: np.ndarray):
        h, w, _ = frame.shape
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_rects = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        faces = []
        for (x, y, bw, bh) in faces_rects:
            margin_x = int(bw * 0.2)
            margin_y = int(bh * 0.2)
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(w, x + bw + margin_x)
            y2 = min(h, y + bh + margin_y)

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            confidence = min((bw * bh) / (w * h) * 10, 1.0)

            faces.append({
                "bbox": (x1, y1, x2 - x1, y2 - y1),
                "confidence": confidence,
                "crop": crop,
            })

        faces.sort(key=lambda f: f["confidence"], reverse=True)
        return faces

    def detect_largest(self, frame: np.ndarray):
        faces = self.detect(frame)
        if not faces:
            return None
        return max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])

    def close(self):
        pass

    def __del__(self):
        pass
