import math
from core.base_exercise import BaseExercise


class PushUpDetector(BaseExercise):
    DOWN_THRESHOLD = 100
    UP_THRESHOLD = 155
    MIN_VISIBILITY = 0.55
    BODY_MIN_VISIBILITY = 0.50
    HIP_SAG_TORSO_RATIO = 0.15
    ASYMMETRY_THRESHOLD_DEG = 22.0
    ELBOW_FLARE_THRESHOLD_DEG = 78.0
    MIN_HAND_WIDTH_RATIO = 0.65
    MAX_HAND_WIDTH_RATIO = 2.20

    LEFT_SHOULDER = 11
    LEFT_ELBOW = 13
    LEFT_WRIST = 15
    RIGHT_SHOULDER = 12
    RIGHT_ELBOW = 14
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28

    def __init__(self):
        super().__init__()
        self._min_elbow_angle = 180.0
        self._last_view_mode = "N/A"
        self._last_elbow_angle = 0
        self._last_left_elbow = 0
        self._last_right_elbow = 0
        self._last_body_alignment = "N/A"
        self._last_hip_status = "N/A"
        self._last_hand_status = "N/A"

    def reset(self) -> None:
        self.reps = 0
        self.stage = None
        self._min_elbow_angle = 180.0
        self._last_view_mode = "N/A"
        self._last_elbow_angle = 0
        self._last_left_elbow = 0
        self._last_right_elbow = 0
        self._last_body_alignment = "N/A"
        self._last_hip_status = "N/A"
        self._last_hand_status = "N/A"
        self.reset_tracking()

    def _dist(self, a, b):
        return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(min(len(a), len(b)))))

    def _midpoint(self, a, b):
        dim = min(len(a), len(b))
        return tuple((a[i] + b[i]) / 2.0 for i in range(dim))

    def _signed_hip_deviation_ratio(self, shoulder_2d, hip_2d, ankle_2d, torso_len):
        """Signed perpendicular offset of hip from shoulder->ankle line (positive = sagging)."""
        sx, sy = shoulder_2d
        ax, ay = ankle_2d
        if ax < sx:
            sx, sy, ax, ay = ax, ay, sx, sy
        hx, hy = hip_2d
        sax, say = ax - sx, ay - sy
        line_len = math.hypot(sax, say)
        if line_len < 1e-4 or torso_len is None or torso_len < 1e-4:
            return 0.0
        perp_dist = (sax * (hy - sy) - say * (hx - sx)) / line_len
        return perp_dist / torso_len

    def _detect_view(self, landmarks, both_arms_visible):
        if not both_arms_visible:
            return "side"
        shoulder_span_2d = abs(
            landmarks[self.LEFT_SHOULDER].x - landmarks[self.RIGHT_SHOULDER].x
        )
        s_mid_x = (landmarks[self.LEFT_SHOULDER].x + landmarks[self.RIGHT_SHOULDER].x) / 2
        h_mid_x = (landmarks[self.LEFT_HIP].x + landmarks[self.RIGHT_HIP].x) / 2
        body_horiz_2d = abs(s_mid_x - h_mid_x)
        torso_len_2d = self.get_torso_length(landmarks, use_3d=False) or 0.1

        if (
            shoulder_span_2d >= 0.9 * max(body_horiz_2d, 1e-4)
            and shoulder_span_2d >= 0.35 * torso_len_2d
        ):
            return "front"
        if shoulder_span_2d >= 0.35 * torso_len_2d:
            return "diagonal"
        return "side"

    def process(self, landmarks, world_landmarks=None, timestamp=None) -> dict:
        left_arm_indices = (self.LEFT_SHOULDER, self.LEFT_ELBOW, self.LEFT_WRIST)
        right_arm_indices = (self.RIGHT_SHOULDER, self.RIGHT_ELBOW, self.RIGHT_WRIST)

        left_arm_ok, left_msg = self.check_framing(
            landmarks, left_arm_indices, label="arms and shoulders"
        )
        right_arm_ok, right_msg = self.check_framing(
            landmarks, right_arm_indices, label="arms and shoulders"
        )
        both_arms_visible = left_arm_ok and right_arm_ok
        arm_framing_ok = left_arm_ok or right_arm_ok
        framing_message = "" if arm_framing_ok else (left_msg or right_msg)

        active_faults = []
        if arm_framing_ok:
            view_mode = self._detect_view(landmarks, both_arms_visible)
            self._last_view_mode = view_mode.upper()

            left_vis = sum(landmarks[i].visibility for i in left_arm_indices)
            right_vis = sum(landmarks[i].visibility for i in right_arm_indices)
            use_left_primary = left_vis >= right_vis

            if both_arms_visible and view_mode in ("front", "diagonal"):
                raw_left = self.calculate_angle(
                    self.get_geometry_point(landmarks, world_landmarks, self.LEFT_SHOULDER),
                    self.get_geometry_point(landmarks, world_landmarks, self.LEFT_ELBOW),
                    self.get_geometry_point(landmarks, world_landmarks, self.LEFT_WRIST),
                )
                raw_right = self.calculate_angle(
                    self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_SHOULDER),
                    self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_ELBOW),
                    self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_WRIST),
                )
                left_elbow = self.smooth_value("left_elbow_angle", raw_left)
                right_elbow = self.smooth_value("right_elbow_angle", raw_right)
                elbow_angle = (left_elbow + right_elbow) / 2.0
                self._last_left_elbow = int(left_elbow)
                self._last_right_elbow = int(right_elbow)
                self._last_elbow_angle = int(elbow_angle)

                # Dual-hand symmetry check while actively bending/pressing.
                arm_diff = abs(left_elbow - right_elbow)
                uneven = elbow_angle < 150.0 and arm_diff > self.ASYMMETRY_THRESHOLD_DEG

                # Hand width relative to shoulder width (scale-invariant in 3D or 2D).
                l_sh = self.get_geometry_point(landmarks, world_landmarks, self.LEFT_SHOULDER)
                r_sh = self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_SHOULDER)
                l_wr = self.get_geometry_point(landmarks, world_landmarks, self.LEFT_WRIST)
                r_wr = self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_WRIST)
                sh_span = self._dist(l_sh, r_sh)
                if sh_span > 1e-4:
                    hand_ratio = self.smooth_value(
                        "hand_width_ratio", self._dist(l_wr, r_wr) / sh_span
                    )
                else:
                    hand_ratio = 1.0
                too_narrow = hand_ratio < self.MIN_HAND_WIDTH_RATIO
                too_wide = hand_ratio > self.MAX_HAND_WIDTH_RATIO

                # Elbow flare angle (hip-shoulder-elbow) when hips are visible and bending.
                hips_visible = (
                    landmarks[self.LEFT_HIP].visibility >= self.BODY_MIN_VISIBILITY
                    and landmarks[self.RIGHT_HIP].visibility >= self.BODY_MIN_VISIBILITY
                )
                flaring = False
                if hips_visible and elbow_angle < 140.0:
                    l_flare = self.calculate_angle(
                        self.get_geometry_point(landmarks, world_landmarks, self.LEFT_HIP),
                        l_sh,
                        self.get_geometry_point(landmarks, world_landmarks, self.LEFT_ELBOW),
                    )
                    r_flare = self.calculate_angle(
                        self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_HIP),
                        r_sh,
                        self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_ELBOW),
                    )
                    max_flare = self.smooth_value("elbow_flare", max(l_flare, r_flare))
                    flaring = max_flare > self.ELBOW_FLARE_THRESHOLD_DEG
                else:
                    self.debounce_fault("elbow_flare", False, timestamp)

                if self.debounce_fault("uneven_arms", uneven, timestamp):
                    active_faults.append("uneven_arms")
                if self.debounce_fault("elbow_flare", flaring, timestamp):
                    active_faults.append("elbow_flare")
                if self.debounce_fault("hands_too_narrow", too_narrow, timestamp):
                    active_faults.append("hands_too_narrow")
                if self.debounce_fault("hands_too_wide", too_wide, timestamp):
                    active_faults.append("hands_too_wide")

                if uneven:
                    self._last_hand_status = "UNEVEN ARMS"
                elif flaring:
                    self._last_hand_status = "ELBOWS FLARING"
                elif too_narrow:
                    self._last_hand_status = "HANDS NARROW"
                elif too_wide:
                    self._last_hand_status = "HANDS WIDE"
                else:
                    self._last_hand_status = "OK"
            else:
                if use_left_primary:
                    s_idx, e_idx, w_idx = left_arm_indices
                else:
                    s_idx, e_idx, w_idx = right_arm_indices
                raw_elbow = self.calculate_angle(
                    self.get_geometry_point(landmarks, world_landmarks, s_idx),
                    self.get_geometry_point(landmarks, world_landmarks, e_idx),
                    self.get_geometry_point(landmarks, world_landmarks, w_idx),
                )
                elbow_angle = self.smooth_value("elbow_angle", raw_elbow)
                self._last_elbow_angle = int(elbow_angle)
                self._last_left_elbow = int(elbow_angle) if use_left_primary else 0
                self._last_right_elbow = 0 if use_left_primary else int(elbow_angle)
                self._last_hand_status = "SIDE VIEW"
                for k in ("uneven_arms", "elbow_flare", "hands_too_narrow", "hands_too_wide"):
                    self.debounce_fault(k, False, timestamp)

            # Rep counting runs whenever the active arm(s) are visible (independent of ankles).
            if elbow_angle < self.DOWN_THRESHOLD:
                self.stage = "down"
                self._min_elbow_angle = min(self._min_elbow_angle, elbow_angle)
            elif elbow_angle >= self.UP_THRESHOLD and self.stage == "down":
                self.stage = "up"
                self.record_rep(timestamp, primary_metric=round(self._min_elbow_angle, 1))
                self._min_elbow_angle = 180.0

            # Back & hip checks run independently whenever hip & ankle are visible.
            if use_left_primary:
                sh_idx, hip_idx, ank_idx = self.LEFT_SHOULDER, self.LEFT_HIP, self.LEFT_ANKLE
            else:
                sh_idx, hip_idx, ank_idx = self.RIGHT_SHOULDER, self.RIGHT_HIP, self.RIGHT_ANKLE

            body_visible = (
                landmarks[hip_idx].visibility >= self.BODY_MIN_VISIBILITY
                and landmarks[ank_idx].visibility >= self.BODY_MIN_VISIBILITY
            )
            if view_mode == "front" and not body_visible:
                self._last_body_alignment = "SIDE VIEW"
                self._last_hip_status = "SIDE VIEW"
                for k in ("poor_body_alignment", "hip_sag", "hip_pike"):
                    self.debounce_fault(k, False, timestamp)
            elif body_visible:
                if view_mode == "diagonal" and (
                    landmarks[self.LEFT_HIP].visibility >= self.BODY_MIN_VISIBILITY
                    and landmarks[self.RIGHT_HIP].visibility >= self.BODY_MIN_VISIBILITY
                    and landmarks[self.LEFT_ANKLE].visibility >= self.BODY_MIN_VISIBILITY
                    and landmarks[self.RIGHT_ANKLE].visibility >= self.BODY_MIN_VISIBILITY
                ):
                    sh_g = self._midpoint(
                        self.get_geometry_point(landmarks, world_landmarks, self.LEFT_SHOULDER),
                        self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_SHOULDER),
                    )
                    hip_g = self._midpoint(
                        self.get_geometry_point(landmarks, world_landmarks, self.LEFT_HIP),
                        self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_HIP),
                    )
                    ank_g = self._midpoint(
                        self.get_geometry_point(landmarks, world_landmarks, self.LEFT_ANKLE),
                        self.get_geometry_point(landmarks, world_landmarks, self.RIGHT_ANKLE),
                    )
                    sh_2d = self._midpoint(
                        self.get_point(landmarks, self.LEFT_SHOULDER),
                        self.get_point(landmarks, self.RIGHT_SHOULDER),
                    )
                    hip_2d = self._midpoint(
                        self.get_point(landmarks, self.LEFT_HIP),
                        self.get_point(landmarks, self.RIGHT_HIP),
                    )
                    ank_2d = self._midpoint(
                        self.get_point(landmarks, self.LEFT_ANKLE),
                        self.get_point(landmarks, self.RIGHT_ANKLE),
                    )
                else:
                    sh_g = self.get_geometry_point(landmarks, world_landmarks, sh_idx)
                    hip_g = self.get_geometry_point(landmarks, world_landmarks, hip_idx)
                    ank_g = self.get_geometry_point(landmarks, world_landmarks, ank_idx)
                    sh_2d = self.get_point(landmarks, sh_idx)
                    hip_2d = self.get_point(landmarks, hip_idx)
                    ank_2d = self.get_point(landmarks, ank_idx)

                raw_body_angle = self.calculate_angle(sh_g, hip_g, ank_g)
                body_angle = self.smooth_value("body_angle", raw_body_angle)

                if body_angle >= 158:
                    self._last_body_alignment = "Straight"
                elif body_angle >= 142:
                    self._last_body_alignment = "Slight Bend"
                else:
                    self._last_body_alignment = "Poor Form"

                if view_mode in ("side", "diagonal"):
                    torso_len_2d = self.get_torso_length(landmarks, use_3d=False)
                    raw_hip_ratio = self._signed_hip_deviation_ratio(
                        sh_2d, hip_2d, ank_2d, torso_len_2d
                    )
                    hip_ratio = self.smooth_value("hip_ratio", raw_hip_ratio)
                    if abs(hip_ratio) <= self.HIP_SAG_TORSO_RATIO:
                        self._last_hip_status = "LEVEL"
                    elif hip_ratio > self.HIP_SAG_TORSO_RATIO:
                        self._last_hip_status = "SAGGING"
                    else:
                        self._last_hip_status = "PIKED UP"
                else:
                    self._last_hip_status = "SIDE VIEW"

                if self.debounce_fault(
                    "poor_body_alignment", self._last_body_alignment == "Poor Form", timestamp
                ):
                    active_faults.append("poor_body_alignment")
                if self.debounce_fault("hip_sag", self._last_hip_status == "SAGGING", timestamp):
                    active_faults.append("hip_sag")
                if self.debounce_fault("hip_pike", self._last_hip_status == "PIKED UP", timestamp):
                    active_faults.append("hip_pike")
            else:
                self._last_body_alignment = "N/A"
                self._last_hip_status = "N/A"
                for k in ("poor_body_alignment", "hip_sag", "hip_pike"):
                    self.debounce_fault(k, False, timestamp)
        else:
            for k in (
                "poor_body_alignment",
                "hip_sag",
                "hip_pike",
                "uneven_arms",
                "elbow_flare",
                "hands_too_narrow",
                "hands_too_wide",
            ):
                self.debounce_fault(k, False, timestamp)

        return {
            "view_mode": self._last_view_mode,
            "reps": self.reps,
            "elbow_angle": self._last_elbow_angle,
            "left_elbow_angle": self._last_left_elbow,
            "right_elbow_angle": self._last_right_elbow,
            "body_alignment": self._last_body_alignment,
            "hip_status": self._last_hip_status,
            "hand_status": self._last_hand_status,
            "framing_ok": arm_framing_ok,
            "framing_message": framing_message,
            "active_faults": active_faults,
            "stats": self.get_session_stats(),
        }
