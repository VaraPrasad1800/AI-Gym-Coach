import argparse
import json
import os
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from detectors.biceps_curl import BicepsCurlDetector
from detectors.lunges import LungesDetector
from detectors.pushup import PushUpDetector
from detectors.shoulder_press import ShoulderPressDetector
from detectors.squat import SquatDetector

DETECTOR_FACTORIES = {
    "Squats": SquatDetector,
    "Push-ups": PushUpDetector,
    "Biceps Curls (Dumbbell)": BicepsCurlDetector,
    "Shoulder Press": ShoulderPressDetector,
    "Lunges": LungesDetector,
}

DEFAULT_MODEL_PATH = Path(__file__).parent / "ml_models" / "pose_landmarker_full.task"


def create_landmarker(model_path: Path):
    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        min_pose_detection_confidence=0.7,
        min_pose_presence_confidence=0.7,
        min_tracking_confidence=0.7,
        output_segmentation_masks=False,
    )
    return vision.PoseLandmarker.create_from_options(options)


def evaluate_video(video_path: str, exercise: str, model_path: Path, expected_reps=None, label=None):
    if exercise not in DETECTOR_FACTORIES:
        raise ValueError(f"Unsupported exercise '{exercise}'. Options: {list(DETECTOR_FACTORIES)}")
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    detector = DETECTOR_FACTORIES[exercise]()
    total_frames = 0
    pose_frames = 0
    framing_ok_frames = 0
    last_metrics = None
    last_ts_ms = -1
    t_start = time.perf_counter()

    try:
        with create_landmarker(model_path) as landmarker:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                ts_ms = int(round((total_frames * 1000.0) / fps))
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                result = landmarker.detect_for_video(mp_image, ts_ms)
                total_frames += 1

                if result.pose_landmarks:
                    pose_frames += 1
                    landmarks_2d = result.pose_landmarks[0]
                    landmarks_3d = (
                        result.pose_world_landmarks[0]
                        if getattr(result, "pose_world_landmarks", None)
                        else None
                    )
                    metrics = detector.process(
                        landmarks_2d,
                        world_landmarks=landmarks_3d,
                        timestamp=ts_ms / 1000.0,
                    )
                    if metrics.get("framing_ok", True):
                        framing_ok_frames += 1
                    last_metrics = metrics
    finally:
        cap.release()

    elapsed_sec = time.perf_counter() - t_start
    predicted_reps = detector.reps
    rep_error = (predicted_reps - expected_reps) if expected_reps is not None else None

    return {
        "label": label or Path(video_path).name,
        "video": str(video_path),
        "exercise": exercise,
        "total_frames": total_frames,
        "pose_detected_pct": round((pose_frames / total_frames) * 100.0, 1) if total_frames else 0.0,
        "framing_ok_pct": round((framing_ok_frames / total_frames) * 100.0, 1) if total_frames else 0.0,
        "predicted_reps": predicted_reps,
        "expected_reps": expected_reps,
        "rep_error": rep_error,
        "avg_ms_per_frame": round((elapsed_sec * 1000.0) / total_frames, 1) if total_frames else 0.0,
        "effective_fps": round(total_frames / elapsed_sec, 1) if elapsed_sec > 0 else 0.0,
        "stats": (last_metrics or {}).get("stats", detector.get_session_stats()),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate AI Gym Coach detectors offline on recorded workout videos."
    )
    parser.add_argument("--video", help="Path to a single video file.")
    parser.add_argument("--exercise", choices=list(DETECTOR_FACTORIES), help="Exercise type for --video.")
    parser.add_argument("--expected-reps", type=int, default=None, help="Optional ground-truth rep count.")
    parser.add_argument(
        "--manifest",
        help="Path to a JSON list of entries: [{video, exercise, expected_reps?, label?}].",
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to pose_landmarker_full.task.")
    parser.add_argument("--output", help="Optional path to write JSON evaluation report.")
    args = parser.parse_args()

    if bool(args.video) == bool(args.manifest):
        parser.error("Provide exactly one of --video or --manifest.")
    if args.video and not args.exercise:
        parser.error("--exercise is required when using --video.")

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    entries = (
        [
            {
                "video": args.video,
                "exercise": args.exercise,
                "expected_reps": args.expected_reps,
            }
        ]
        if args.video
        else json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    )

    results = []
    for entry in entries:
        res = evaluate_video(
            video_path=entry["video"],
            exercise=entry["exercise"],
            model_path=model_path,
            expected_reps=entry.get("expected_reps"),
            label=entry.get("label"),
        )
        results.append(res)
        err_str = f" (expected {res['expected_reps']}, error {res['rep_error']:+d})" if res["expected_reps"] is not None else ""
        print(
            f"[{res['exercise']}] {res['label']}: "
            f"{res['predicted_reps']} reps{err_str} | "
            f"pose={res['pose_detected_pct']}% | framing={res['framing_ok_pct']}% | "
            f"{res['avg_ms_per_frame']} ms/frame ({res['effective_fps']} FPS) | "
            f"faults={res['stats']['fault_counts']}"
        )

    with_truth = [r for r in results if r["rep_error"] is not None]
    if with_truth:
        mae = sum(abs(r["rep_error"]) for r in with_truth) / len(with_truth)
        print(f"\nOverall Rep Count MAE across {len(with_truth)} labeled clip(s): {mae:.2f}")

    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
