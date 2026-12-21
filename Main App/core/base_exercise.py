import math
import time
from abc import ABC, abstractmethod


class BaseExercise(ABC):
    MIN_VISIBILITY = 0.55
    SMOOTHING_ALPHA = 0.65
    FAULT_HOLD_SECONDS = 0.25
    FRAME_MARGIN = 0.02

    def __init__(self):
        self.reps = 0
        self.stage = None
        self._smoothed = {}
        self._fault_since = {}
        self._fault_active_prev = {}
        self._fault_counts = {}
        self._rep_durations = []
        self._last_rep_ts = None
        self._last_metric_samples = []

    def reset_tracking(self):
        self._smoothed.clear()
        self._fault_since.clear()
        self._fault_active_prev.clear()
        self._fault_counts.clear()
        self._rep_durations.clear()
        self._last_rep_ts = None
        self._last_metric_samples.clear()

    def calculate_angle(self, a, b, c):
        """Compute angle ABC in degrees for either 2D (x, y) or 3D (x, y, z) points."""
        dim = min(len(a), len(b), len(c))
        va = [a[i] - b[i] for i in range(dim)]
        vc = [c[i] - b[i] for i in range(dim)]

        dot = sum(x * y for x, y in zip(va, vc))
        mag_a = math.sqrt(sum(x * x for x in va))
        mag_c = math.sqrt(sum(y * y for y in vc))

        if mag_a * mag_c == 0:
            return 0.0

        cos_angle = max(-1.0, min(1.0, dot / (mag_a * mag_c)))
        return math.degrees(math.acos(cos_angle))

    def get_point(self, landmarks, idx):
        p = landmarks[idx]
        return (p.x, p.y)

    def get_point_3d(self, landmarks, idx):
        p = landmarks[idx]
        return (p.x, p.y, getattr(p, "z", 0.0))

    def get_geometry_point(self, landmarks_2d, world_landmarks, idx):
        if world_landmarks is not None:
            return self.get_point_3d(world_landmarks, idx)
        return self.get_point(landmarks_2d, idx)

    def get_torso_length(self, landmarks, left_shoulder=11, right_shoulder=12, left_hip=23, right_hip=24, use_3d=False):
        """Return shoulder-midpoint to hip-midpoint distance for scale-invariant thresholds."""
        if use_3d:
            ls = self.get_point_3d(landmarks, left_shoulder)
            rs = self.get_point_3d(landmarks, right_shoulder)
            lh = self.get_point_3d(landmarks, left_hip)
            rh = self.get_point_3d(landmarks, right_hip)
            s_mid = tuple((ls[i] + rs[i]) / 2 for i in range(3))
            h_mid = tuple((lh[i] + rh[i]) / 2 for i in range(3))
            dist = math.sqrt(sum((s_mid[i] - h_mid[i]) ** 2 for i in range(3)))
        else:
            s_mid_x = (landmarks[left_shoulder].x + landmarks[right_shoulder].x) / 2
            s_mid_y = (landmarks[left_shoulder].y + landmarks[right_shoulder].y) / 2
            h_mid_x = (landmarks[left_hip].x + landmarks[right_hip].x) / 2
            h_mid_y = (landmarks[left_hip].y + landmarks[right_hip].y) / 2
            dist = math.hypot(s_mid_x - h_mid_x, s_mid_y - h_mid_y)
        return dist if dist > 1e-4 else None

    def smooth_value(self, key, value, alpha=None):
        """Exponential moving average to reduce frame-to-frame landmark jitter."""
        a = self.SMOOTHING_ALPHA if alpha is None else alpha
        prev = self._smoothed.get(key)
        if prev is None:
            smoothed = float(value)
        else:
            smoothed = a * float(value) + (1.0 - a) * prev
        self._smoothed[key] = smoothed
        return smoothed

    def debounce_fault(self, fault_name, is_active, now=None, hold_seconds=None):
        """Return True only after a fault stays active continuously for hold_seconds."""
        ts = time.monotonic() if now is None else now
        hold = self.FAULT_HOLD_SECONDS if hold_seconds is None else hold_seconds

        if not is_active:
            self._fault_since.pop(fault_name, None)
            self._fault_active_prev[fault_name] = False
            return False

        if fault_name not in self._fault_since:
            self._fault_since[fault_name] = ts

        confirmed = (ts - self._fault_since[fault_name]) >= hold
        if confirmed and not self._fault_active_prev.get(fault_name, False):
            self._fault_counts[fault_name] = self._fault_counts.get(fault_name, 0) + 1
            self._fault_active_prev[fault_name] = True
        return confirmed

    def check_framing(self, landmarks_2d, required_indices, label="body"):
        """Check visibility and 2D frame boundaries before trusting angles or counting reps."""
        clipped = False
        low_vis = False
        for idx in required_indices:
            lm = landmarks_2d[idx]
            if lm.visibility < self.MIN_VISIBILITY:
                low_vis = True
            if (
                lm.x < self.FRAME_MARGIN
                or lm.x > (1.0 - self.FRAME_MARGIN)
                or lm.y < self.FRAME_MARGIN
                or lm.y > (1.0 - self.FRAME_MARGIN)
            ):
                clipped = True

        if clipped:
            return False, f"Step back: keep your {label} inside the frame."
        if low_vis:
            return False, f"Adjust position so your {label} is clearly visible."
        return True, ""

    def record_rep(self, now=None, primary_metric=None):
        ts = time.monotonic() if now is None else now
        self.reps += 1
        if self._last_rep_ts is not None:
            dt = ts - self._last_rep_ts
            if 0.3 <= dt <= 20.0:
                self._rep_durations.append(dt)
        self._last_rep_ts = ts
        if primary_metric is not None:
            self._last_metric_samples.append(primary_metric)

    def get_session_stats(self):
        avg_rep_sec = (
            round(sum(self._rep_durations) / len(self._rep_durations), 2)
            if self._rep_durations
            else None
        )
        avg_primary = (
            round(sum(self._last_metric_samples) / len(self._last_metric_samples), 1)
            if self._last_metric_samples
            else None
        )
        return {
            "fault_counts": dict(self._fault_counts),
            "avg_rep_sec": avg_rep_sec,
            "avg_primary_metric": avg_primary,
        }

    @abstractmethod
    def process(self, landmarks, world_landmarks=None, timestamp=None):
        pass

    @abstractmethod
    def reset(self):
        pass
