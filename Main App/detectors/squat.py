from core.base_exercise import BaseExercise


class SquatDetector(BaseExercise):
    DOWN_THRESHOLD = 100
    UP_THRESHOLD = 160
    SHALLOW_ATTEMPT_ANGLE = 140
    REVERSAL_MARGIN = 8
    FORWARD_LEAN_ANGLE = 130
    MIN_VISIBILITY = 0.7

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
        self._depth_status = "N/A"
        self._last_knee_angle = 0
        self._last_back_angle = 0

    def reset(self):
        self.reps = 0
        self.stage = None
        self._min_knee_angle = 180.0
        self._depth_status = "N/A"
        self._last_knee_angle = 0
        self._last_back_angle = 0
        self.reset_tracking()

    def process(self, landmarks, world_landmarks=None, timestamp=None):
        left_vis = landmarks[self.LEFT_KNEE].visibility
        right_vis = landmarks[self.RIGHT_KNEE].visibility

        if left_vis >= right_vis:
            hip_idx, knee_idx, ankle_idx, shoulder_idx = (
                self.LEFT_HIP,
                self.LEFT_KNEE,
                self.LEFT_ANKLE,
                self.LEFT_SHOULDER,
            )
        else:
            hip_idx, knee_idx, ankle_idx, shoulder_idx = (
                self.RIGHT_HIP,
                self.RIGHT_KNEE,
                self.RIGHT_ANKLE,
                self.RIGHT_SHOULDER,
            )

        framing_ok, framing_message = self.check_framing(
            landmarks,
            (shoulder_idx, hip_idx, knee_idx, ankle_idx),
            label="full body (shoulder to ankle)",
        )

        raw_knee_angle = self.calculate_angle(
            self.get_geometry_point(landmarks, world_landmarks, hip_idx),
            self.get_geometry_point(landmarks, world_landmarks, knee_idx),
            self.get_geometry_point(landmarks, world_landmarks, ankle_idx),
        )
        raw_back_angle = self.calculate_angle(
            self.get_geometry_point(landmarks, world_landmarks, shoulder_idx),
            self.get_geometry_point(landmarks, world_landmarks, hip_idx),
            self.get_geometry_point(landmarks, world_landmarks, knee_idx),
        )

        active_faults = []
        if framing_ok:
            knee_angle = self.smooth_value("knee_angle", raw_knee_angle)
            back_angle = self.smooth_value("back_angle", raw_back_angle)
            self._last_knee_angle = int(knee_angle)
            self._last_back_angle = int(back_angle)

            if knee_angle < self.DOWN_THRESHOLD:
                self.stage = "down"
                self._min_knee_angle = min(self._min_knee_angle, knee_angle)
                self._depth_status = "GOOD DEPTH"
            elif knee_angle >= self.UP_THRESHOLD:
                if self.stage == "down":
                    self.record_rep(timestamp, primary_metric=round(self._min_knee_angle, 1))
                    self._depth_status = "STANDING"
                elif self.stage == "descending" and self._min_knee_angle <= self.SHALLOW_ATTEMPT_ANGLE:
                    self._depth_status = "TOO HIGH"
                else:
                    self._depth_status = "STANDING"
                self.stage = "up"
                self._min_knee_angle = 180.0
            else:
                if self.stage == "down":
                    self._depth_status = "RISING"
                else:
                    self.stage = "descending"
                    self._min_knee_angle = min(self._min_knee_angle, knee_angle)
                    if (
                        self._min_knee_angle <= self.SHALLOW_ATTEMPT_ANGLE
                        and knee_angle > self._min_knee_angle + self.REVERSAL_MARGIN
                    ):
                        self._depth_status = "TOO HIGH"
                    else:
                        self._depth_status = "DESCENDING"

            if self.debounce_fault("squat_too_high", self._depth_status == "TOO HIGH", timestamp):
                active_faults.append("squat_too_high")
            if self.debounce_fault(
                "forward_lean",
                self.stage in ("descending", "down") and back_angle < self.FORWARD_LEAN_ANGLE,
                timestamp,
            ):
                active_faults.append("forward_lean")
        else:
            self.debounce_fault("squat_too_high", False, timestamp)
            self.debounce_fault("forward_lean", False, timestamp)

        return {
            "reps": self.reps,
            "knee_angle": self._last_knee_angle,
            "back_angle": self._last_back_angle,
            "depth_status": self._depth_status,
            "framing_ok": framing_ok,
            "framing_message": framing_message,
            "active_faults": active_faults,
            "stats": self.get_session_stats(),
        }
