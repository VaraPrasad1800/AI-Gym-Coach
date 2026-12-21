import math
from core.base_exercise import BaseExercise


class BicepsCurlDetector(BaseExercise):
    UP_THRESHOLD = 50
    DOWN_THRESHOLD = 160
    MIN_VISIBILITY = 0.7
    ELBOW_DRIFT_TORSO_RATIO = 0.22
    SWING_THRESHOLD = 15

    LEFT_SHOULDER = 11
    LEFT_ELBOW = 13
    LEFT_WRIST = 15
    RIGHT_SHOULDER = 12
    RIGHT_ELBOW = 14
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24

    def __init__(self):
        super().__init__()
        self._min_elbow_angle = 180.0
        self._last_elbow_angle = 0
        self._last_shoulder_status = "N/A"
        self._last_swing_status = "N/A"

    def reset(self) -> None:
        self.reps = 0
        self.stage = None
        self._min_elbow_angle = 180.0
        self._last_elbow_angle = 0
        self._last_shoulder_status = "N/A"
        self._last_swing_status = "N/A"
        self.reset_tracking()

    def process(self, landmarks, world_landmarks=None, timestamp=None) -> dict:
        use_3d = world_landmarks is not None
        geom = world_landmarks if use_3d else landmarks

        left_vis = landmarks[self.LEFT_ELBOW].visibility
        right_vis = landmarks[self.RIGHT_ELBOW].visibility

        if left_vis >= right_vis:
            shoulder_idx = self.LEFT_SHOULDER
            elbow_idx = self.LEFT_ELBOW
            wrist_idx = self.LEFT_WRIST
            hip_idx = self.LEFT_HIP
        else:
            shoulder_idx = self.RIGHT_SHOULDER
            elbow_idx = self.RIGHT_ELBOW
            wrist_idx = self.RIGHT_WRIST
            hip_idx = self.RIGHT_HIP

        framing_ok, framing_message = self.check_framing(
            landmarks,
            (shoulder_idx, elbow_idx, wrist_idx, hip_idx),
            label="upper body and arm",
        )

        active_faults = []
        if framing_ok:
            raw_elbow_angle = self.calculate_angle(
                self.get_geometry_point(landmarks, world_landmarks, shoulder_idx),
                self.get_geometry_point(landmarks, world_landmarks, elbow_idx),
                self.get_geometry_point(landmarks, world_landmarks, wrist_idx),
            )
            elbow_angle = self.smooth_value("elbow_angle", raw_elbow_angle)
            self._last_elbow_angle = int(elbow_angle)

            if elbow_angle < self.UP_THRESHOLD:
                self.stage = "up"
                self._min_elbow_angle = min(self._min_elbow_angle, elbow_angle)
            elif elbow_angle > self.DOWN_THRESHOLD and self.stage == "up":
                self.stage = "down"
                self.record_rep(timestamp, primary_metric=round(self._min_elbow_angle, 1))
                self._min_elbow_angle = 180.0

            torso_len = self.get_torso_length(geom, use_3d=use_3d)
            if torso_len is not None:
                raw_drift_ratio = abs(geom[elbow_idx].x - geom[shoulder_idx].x) / torso_len
            else:
                raw_drift_ratio = 0.0
            drift_ratio = self.smooth_value("elbow_drift_ratio", raw_drift_ratio)

            if drift_ratio <= self.ELBOW_DRIFT_TORSO_RATIO:
                self._last_shoulder_status = "STABLE"
            else:
                self._last_shoulder_status = "ELBOW DRIFTING"

            shoulder_mid_x = (geom[self.LEFT_SHOULDER].x + geom[self.RIGHT_SHOULDER].x) / 2
            shoulder_mid_y = (geom[self.LEFT_SHOULDER].y + geom[self.RIGHT_SHOULDER].y) / 2
            hip_mid_x = (geom[self.LEFT_HIP].x + geom[self.RIGHT_HIP].x) / 2
            hip_mid_y = (geom[self.LEFT_HIP].y + geom[self.RIGHT_HIP].y) / 2

            dx = shoulder_mid_x - hip_mid_x
            dy = shoulder_mid_y - hip_mid_y
            if use_3d:
                shoulder_mid_z = (geom[self.LEFT_SHOULDER].z + geom[self.RIGHT_SHOULDER].z) / 2
                hip_mid_z = (geom[self.LEFT_HIP].z + geom[self.RIGHT_HIP].z) / 2
                dz = shoulder_mid_z - hip_mid_z
                horiz = math.hypot(dx, dz)
            else:
                horiz = abs(dx)

            raw_torso_angle = self._safe_angle(horiz, dy)
            torso_angle_from_vertical = self.smooth_value("torso_angle_vertical", raw_torso_angle)

            if torso_angle_from_vertical <= self.SWING_THRESHOLD:
                self._last_swing_status = "NO SWING"
            else:
                self._last_swing_status = "SWINGING"

            if self.debounce_fault("torso_swing", self._last_swing_status == "SWINGING", timestamp):
                active_faults.append("torso_swing")
            if self.debounce_fault(
                "elbow_drift", self._last_shoulder_status == "ELBOW DRIFTING", timestamp
            ):
                active_faults.append("elbow_drift")
        else:
            self.debounce_fault("torso_swing", False, timestamp)
            self.debounce_fault("elbow_drift", False, timestamp)

        return {
            "reps": self.reps,
            "elbow_angle": self._last_elbow_angle,
            "shoulder_status": self._last_shoulder_status,
            "swing_status": self._last_swing_status,
            "framing_ok": framing_ok,
            "framing_message": framing_message,
            "active_faults": active_faults,
            "stats": self.get_session_stats(),
        }

    def _safe_angle(self, horiz, dy):
        return math.degrees(math.atan2(abs(horiz), abs(dy))) if dy != 0 else 0.0
