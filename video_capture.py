"""
Captura de vídeo em thread separada.
"""

import cv2
import threading
import time


class VideoCapture:
    """Threaded video capture wrapper."""

    def __init__(self, source: int = 0, width: int = 640, height: int = 480):
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # minimize lag

        self._frame = None
        self._ret = False
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._fps = 0.0

    def start(self):
        if not self.cap.isOpened():
            raise RuntimeError("Camera not available")
        self._thread.start()
        time.sleep(0.3)  # wait for first frame
        return self

    def _update(self):
        t0 = time.perf_counter()
        count = 0
        while not self._stopped.is_set():
            ret, frame = self.cap.read()
            with self._lock:
                self._ret = ret
                self._frame = frame
            count += 1
            elapsed = time.perf_counter() - t0
            if elapsed >= 1.0:
                self._fps = count / elapsed
                count = 0
                t0 = time.perf_counter()

    def read(self):
        with self._lock:
            return self._ret, self._frame.copy() if self._frame is not None else None

    @property
    def fps(self) -> float:
        return self._fps

    def stop(self):
        self._stopped.set()
        self._thread.join(timeout=2.0)
        self.cap.release()

    def __del__(self):
        if self.cap.isOpened():
            self.stop()
