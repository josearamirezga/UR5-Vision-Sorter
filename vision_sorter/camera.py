"""Explicit camera selection, separate startup readiness, and bounded fresh reads."""
from __future__ import annotations
import threading
import time
import cv2

class CameraError(RuntimeError):
    pass

class Camera:
    def __init__(self, settings):
        self.settings = dict(settings)
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.frame = None
        self.started_at = 0.0
        self.error = ""
        self.state = "not started"
        self.frames_read = 0
        self.warmup_remaining = self.settings["warmup_frames"]
        self.thread = threading.Thread(target=self._run, name="inspection-camera", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=2)

    def _state(self, value):
        with self.condition:
            self.state = value
            self.condition.notify_all()

    def _run(self):
        cap = None
        try:
            self._state("opening device")
            backend = {"DSHOW":cv2.CAP_DSHOW, "MSMF":cv2.CAP_MSMF, "ANY":cv2.CAP_ANY}[self.settings["backend"]]
            cap = cv2.VideoCapture(self.settings["index"], backend)
            if not cap.isOpened():
                raise CameraError(f"Cannot open camera index {self.settings['index']} with {self.settings['backend']}")
            for name,key,value in (
                ("width",cv2.CAP_PROP_FRAME_WIDTH,self.settings["width"]),
                ("height",cv2.CAP_PROP_FRAME_HEIGHT,self.settings["height"]),
                ("frame rate",cv2.CAP_PROP_FPS,self.settings["fps"]),
                ("buffer",cv2.CAP_PROP_BUFFERSIZE,1)):
                if self.stop_event.is_set():
                    return
                self._state(f"configuring {name}")
                cap.set(key,value)  # A backend may reject a property; do not switch devices.
            self._state("warming up" if self.warmup_remaining else "reading first frame")
            while not self.stop_event.is_set():
                started = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise CameraError("Selected camera disconnected or returned an empty frame")
                with self.condition:
                    self.frames_read += 1
                    if self.warmup_remaining:
                        self.warmup_remaining -= 1
                    else:
                        self.frame, self.started_at = frame, started
                        self.state = "streaming"
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = str(exc)
                self.state = "failed"
                self.condition.notify_all()
        finally:
            if cap is not None:
                cap.release()

    def _diagnostic(self):
        return (f"camera index {self.settings['index']} / {self.settings['backend']}; "
                f"{self.state}; {self.frames_read} frames read; "
                f"{self.warmup_remaining} warmup frames remaining")

    def wait_ready(self, timeout=None):
        """Wait for open/configure/warmup BEFORE using short inspection deadlines.

        Startup never extends an individual robot inspection. The server calls this
        before listening, and preview calls it before creating its image windows.
        """
        timeout = self.settings.get("startup_timeout_s",15.0) if timeout is None else timeout
        deadline = time.monotonic()+timeout
        with self.condition:
            while not self.error and not self.stop_event.is_set():
                if self.frame is not None:
                    return
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    break
                self.condition.wait(remaining)
            raise CameraError(self.error or (
                f"Camera startup did not finish within {timeout:g}s ({self._diagnostic()}). "
                "Close other camera apps and verify this index/backend in config.json."))

    def capture(self, after, timeout):
        """Wait only for a fresh frame; preserve the per-inspection time budget."""
        deadline = time.monotonic()+timeout
        with self.condition:
            while not self.error and not self.stop_event.is_set():
                if self.frame is not None and self.started_at > after:
                    return self.frame.copy()
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    break
                self.condition.wait(remaining)
            raise CameraError(self.error or (
                f"No fresh frame within the {timeout:g}s capture deadline ({self._diagnostic()})"))

class ImageSource:
    """Explicit offline replay source; never a camera fallback."""
    def __init__(self, path):
        self.path = str(path)

    def capture(self, after, timeout):
        image = cv2.imread(self.path)
        if image is None:
            raise CameraError(f"Cannot read replay image: {self.path}")
        return image
