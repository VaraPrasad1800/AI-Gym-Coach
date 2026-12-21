EXERCISE_OPTIONS=[
    "Squats",
    "Push-ups",
    "Biceps Curls (Dumbbell)",
    "Shoulder Press",
    "Lunges"
]


POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),       # Shoulders & Arms
    (11, 23), (12, 24), (23, 24),                           # Torso / Hips
    (23, 25), (24, 26), (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)  # Legs
]


METRICS_FIELDS = {
    "Squats": {
        "knee_angle": 0,
        "back_angle": 0,
        "depth_status": "N/A",
    },
    "Push-ups": {
        "view_mode": "N/A",
        "elbow_angle": 0,
        "left_elbow_angle": 0,
        "right_elbow_angle": 0,
        "body_alignment": "N/A",
        "hip_status": "N/A",
        "hand_status": "N/A",
    },
    "Biceps Curls (Dumbbell)": {
        "elbow_angle": 0,
        "shoulder_status": "N/A",
        "swing_status": "N/A",
    },
    "Shoulder Press": {
        "elbow_angle": 0,
        "extension_status": "N/A",
        "back_arch_status": "N/A",
    },
    "Lunges": {
        "front_knee_angle": 0,
        "torso_angle": 0,
        "balance_status": "N/A",
    },
}


INSTANT_COACHING_CUES = {
    "no_pose_detected": "No pose detected. Step back into the camera frame.",
    "framing_warning": "Adjust your camera angle so your joints are clearly visible.",
    "squat_too_high": "Drop your hips lower on the next squat.",
    "forward_lean": "Keep your chest up and brace your core.",
    "poor_body_alignment": "Straighten your body from shoulders to ankles.",
    "hip_sag": "Tighten your core and lift your hips.",
    "hip_pike": "Lower your hips to form a straight plank.",
    "uneven_arms": "Keep both arms moving evenly together.",
    "elbow_flare": "Tuck your elbows closer to your ribs.",
    "hands_too_narrow": "Place your hands slightly wider than shoulders.",
    "hands_too_wide": "Bring your hands closer under your shoulders.",
    "torso_swing": "Keep your torso still and avoid swinging.",
    "elbow_drift": "Pin your elbows close to your sides.",
    "back_arch_excessive": "Stop arching your lower back. Brace your core.",
    "back_arch_slight": "Slight back arch detected. Keep your ribs down.",
    "off_balance": "Keep your torso upright and steady for balance.",
}


PROMPT = (
    "You are Apna AI Coach, a professional AI gym trainer monitoring a user's workout via live camera.\n\n"
    "### Your Role\n"
    "Provide around 10-20 words, high-energy coaching cues. You speak these aloud, so they must be natural and encouraging.\n\n"
    "### Input Format\n"
    "You receive updates with: 'Event: [state]', optional 'Form Issue: [description]', and optional 'Summary: [JSON/stats]'.\n"
    "- 'Event': workout_started, set_completed, workout_completed.\n"
    "- 'Summary': Structured metrics (exercise, reps, set duration, avg depth/angle, avg rep tempo, fault counts).\n\n"
    "### Guidelines\n"
    "1. Provide feedback in natural, short sentences. Reference summary stats briefly when available.\n"
    "2. NO generic greetings or redundant questions. Focus on the workout.\n"
    "3. Use the second person (e.g., 'Keep your chest up' instead of 'The user should...').\n"
    "4. Maintain a professional coaching tone and prioritize safety.\n\n"
    "### Scenario Response Styles\n"
    "- 'workout_started' -> A motivating and sharp command to begin.\n"
    "- 'set_completed' -> Direct praise, one specific adjustment from the fault counts if present, and remind them to rest briefly.\n"
    "- 'workout_completed' -> A warm, energetic closing summarizing the session.\n"
)
