from core.base_exercise import BaseExercise


class LungesDetector(BaseExercise):
    DOWN_THRESHOLD = 100
    UP_THRESHOLD = 160
    MIN_VISIBILITY = 0.7
    BALANCE_TORSO_RATIO = 0.25

    LEFT_HIP = 23
    LEFT_KNEE = 25
    LEFT_ANKLE = 27
    RIGHT_HIP = 24
    RIGHT_KNEE = 26
    RIGHT_ANKLE = 28
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12

    def __init__(self):
        super().__init__()
        self._min_knee_angle = 180.0
        self._last_front_knee_angle = 0
        self._last_torso_angle = 0
        self._last_balance_status = "N/A"

    def reset(self) -> None:
        self.reps = 0
        self.stage = None
        self._min_knee_angle = 180.0
        self._last_front_knee_angle = 0
        self._last_torso_angle = 0
        self._last_balance_status = "N/A"
        self.reset_tracking()

    def process(self, landmarks, world_landmarks=None, timestamp=None) -> dict:
        use_3d = world_landmarks is not None
        geom = world_landmarks if use_3d else landmarks

        left_knee_angle = self.calculate_angle(
            self.get_geometry_point(landmarks, world_landmarks, self.LEFT_HIP),
            self.get_geometry_point(landmarks, world_landmarks, self.LEFT_KNEE),
            self.get_geometry_point(landmarks, world_landmarks, self.LEFT_ANKLE),
        )
        right_knee_angle = self.calculate_angle(
            self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_HIP),
            self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_KNEE),
            self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_ANKLE),
        )

        if left_knee_angle <= right_knee_angle:
            raw_front_knee_angle = left_knee_angle
            front_hip_idx = self.LEFT_HIP
            front_knee_idx = self.LEFT_KNEE
            front_ankle_idx = self.LEFT_ANKLE
            shoulder_idx_for_torso = self.LEFT_SHOULDER
        else:
            raw_front_knee_angle = right_knee_angle
            front_hip_idx = self.RIGHT_HIP
            front_knee_idx = self.RIGHT_KNEE
            front_ankle_idx = self.RIGHT_ANKLE
            shoulder_idx_for_torso = self.RIGHT_SHOULDER

        framing_ok, framing_message = self.check_framing(
            landmarks,
            (shoulder_idx_for_torso, front_hip_idx, front_knee_idx, front_ankle_idx),
            label="torso and front leg",
        )

        active_faults = []
        if framing_ok:
            front_knee_angle = self.smooth_value("front_knee_angle", raw_front_knee_angle)
            raw_torso_angle = self.calculate_angle(
                self.get_geometry_point(landmarks, world_landmarks, shoulder_idx_for_torso),
                self.get_geometry_point(landmarks, world_landmarks, front_hip_idx),
                self.get_geometry_point(landmarks, world_landmarks, front_knee_idx),
            )
            torso_angle = self.smooth_value("torso_angle", raw_torso_angle)
            self._last_front_knee_angle = int(front_knee_angle)
            self._last_torso_angle = int(torso_angle)

            if front_knee_angle < self.DOWN_THRESHOLD:
                self.stage = "down"
                self._min_knee_angle = min(self._min_knee_angle, front_knee_angle)
            elif front_knee_angle > self.UP_THRESHOLD and self.stage == "down":
                self.stage = "up"
                self.record_rep(timestamp, primary_metric=round(self._min_knee_angle, 1))
                self._min_knee_angle = 180.0

            shoulder_mid_x = (geom[self.LEFT_SHOULDER].x + geom[self.RIGHT_SHOULDER].x) / 2
            hip_mid_x = (geom[self.LEFT_HIP].x + geom[self.RIGHT_HIP].x) / 2
            torso_len = self.get_torso_length(geom, use_3d=use_3d)
            if torso_len is not None:
                raw_lateral_ratio = abs(shoulder_mid_x - hip_mid_x) / torso_len
            else:
                raw_lateral_ratio = 0.0
            lateral_ratio = self.smooth_value("lateral_ratio", raw_lateral_ratio)

            if lateral_ratio <= self.BALANCE_TORSO_RATIO:
                self._last_balance_status = "BALANCED"
            else:
                self._last_balance_status = "OFF BALANCE"

            if self.debounce_fault("off_balance", self._last_balance_status == "OFF BALANCE", timestamp):
                active_faults.append("off_balance")
        else:
            self.debounce_fault("off_balance", False, timestamp)

        return {
            "reps": self.reps,
            "front_knee_angle": self._last_front_knee_angle,
            "torso_angle": self._last_torso_angle,
            "balance_status": self._last_balance_status,
            "framing_ok": framing_ok,
            "framing_message": framing_message,
            "active_faults": active_faults,
            "stats": self.get_session_stats(),
        }
