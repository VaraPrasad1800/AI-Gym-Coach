from core.base_exercise import BaseExercise


class ShoulderPressDetector(BaseExercise):
    UP_THRESHOLD = 160
    DOWN_THRESHOLD = 90
    MIN_VISIBILITY = 0.7

    LEFT_SHOULDER = 11
    LEFT_ELBOW = 13
    LEFT_WRIST = 15
    RIGHT_SHOULDER = 12
    RIGHT_ELBOW = 14
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26

    def __init__(self):
        super().__init__()
        self._max_elbow_angle = 0.0
        self._last_elbow_angle = 0
        self._last_extension_status = "N/A"
        self._last_back_arch_status = "N/A"

    def reset(self) -> None:
        self.reps = 0
        self.stage = None
        self._max_elbow_angle = 0.0
        self._last_elbow_angle = 0
        self._last_extension_status = "N/A"
        self._last_back_arch_status = "N/A"
        self.reset_tracking()

    def process(self, landmarks, world_landmarks=None, timestamp=None) -> dict:
        left_vis = landmarks[self.LEFT_ELBOW].visibility
        right_vis = landmarks[self.RIGHT_ELBOW].visibility

        if left_vis >= right_vis:
            shoulder_idx = self.LEFT_SHOULDER
            elbow_idx = self.LEFT_ELBOW
            wrist_idx = self.LEFT_WRIST
            hip_idx = self.LEFT_HIP
            knee_idx = self.LEFT_KNEE
        else:
            shoulder_idx = self.RIGHT_SHOULDER
            elbow_idx = self.RIGHT_ELBOW
            wrist_idx = self.RIGHT_WRIST
            hip_idx = self.RIGHT_HIP
            knee_idx = self.RIGHT_KNEE

        framing_ok, framing_message = self.check_framing(
            landmarks,
            (shoulder_idx, elbow_idx, wrist_idx, hip_idx),
            label="upper body, arm, and hips",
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

            if elbow_angle > self.UP_THRESHOLD:
                self.stage = "up"
                self._max_elbow_angle = max(self._max_elbow_angle, elbow_angle)
            elif elbow_angle < self.DOWN_THRESHOLD and self.stage == "up":
                self.stage = "down"
                self.record_rep(timestamp, primary_metric=round(self._max_elbow_angle, 1))
                self._max_elbow_angle = 0.0

            if elbow_angle >= self.UP_THRESHOLD:
                self._last_extension_status = "FULL EXTENSION"
            elif elbow_angle >= 130:
                self._last_extension_status = "NEARLY EXTENDED"
            elif elbow_angle >= self.DOWN_THRESHOLD:
                self._last_extension_status = "PRESSING"
            else:
                self._last_extension_status = "START POSITION"

            if landmarks[knee_idx].visibility >= self.MIN_VISIBILITY:
                raw_back_angle = self.calculate_angle(
                    self.get_geometry_point(landmarks, world_landmarks, shoulder_idx),
                    self.get_geometry_point(landmarks, world_landmarks, hip_idx),
                    self.get_geometry_point(landmarks, world_landmarks, knee_idx),
                )
                back_angle = self.smooth_value("back_angle", raw_back_angle)

                if back_angle >= 160:
                    self._last_back_arch_status = "Neutral"
                elif back_angle >= 140:
                    self._last_back_arch_status = "Slight Arch"
                else:
                    self._last_back_arch_status = "Excessive Arch"
            else:
                self._last_back_arch_status = "N/A"

            if self.debounce_fault(
                "back_arch_excessive",
                self._last_back_arch_status == "Excessive Arch",
                timestamp,
            ):
                active_faults.append("back_arch_excessive")
            if self.debounce_fault(
                "back_arch_slight",
                self._last_back_arch_status == "Slight Arch",
                timestamp,
            ):
                active_faults.append("back_arch_slight")
        else:
            self.debounce_fault("back_arch_excessive", False, timestamp)
            self.debounce_fault("back_arch_slight", False, timestamp)

        return {
            "reps": self.reps,
            "elbow_angle": self._last_elbow_angle,
            "extension_status": self._last_extension_status,
            "back_arch_status": self._last_back_arch_status,
            "framing_ok": framing_ok,
            "framing_message": framing_message,
            "active_faults": active_faults,
            "stats": self.get_session_stats(),
        }
