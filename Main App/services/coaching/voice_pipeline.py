import logging
import queue
import threading
import time
import streamlit as st
from services.config.workout_config import INSTANT_COACHING_CUES

logger = logging.getLogger(__name__)


class VoicePipeline:
    MAJOR_EVENTS = {"workout_started", "set_completed", "workout_completed"}
    COOLDOWN_SECONDS = 5.0
    GLOBAL_GAP_SECONDS = 1.5

    def __init__(self, llm, tts):
        self.llm = llm
        self.tts = tts
        self.last_spoken_at = 0.0
        self._last_spoken_by_key = {}
        self._tts_cache = {}
        self._lock = threading.Lock()
        self._job_queue = queue.Queue(maxsize=4)
        self._result_queue = queue.Queue()
        self._worker_thread = None
        self._in_flight = False

    def _ensure_worker(self):
        with self._lock:
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(
                    target=self._worker_loop,
                    name="VoicePipelineWorker",
                    daemon=True,
                )
                self._worker_thread.start()

    def _worker_loop(self):
        while True:
            event, exercise, metrics, summary = self._job_queue.get()
            try:
                result = self.process_event(event, exercise, metrics, summary=summary)
                if result:
                    self._result_queue.put(result)
            except Exception as exc:
                logger.warning("VoicePipeline background error for %s: %s", event, exc)
            finally:
                with self._lock:
                    self._in_flight = False
                self._job_queue.task_done()

    def is_busy(self):
        with self._lock:
            return self._in_flight or not self._job_queue.empty()

    def has_pending_result(self):
        return not self._result_queue.empty()

    def submit_event(self, event, exercise, metrics=None, summary=None):
        """Enqueue a coaching event on the background thread without blocking the UI."""
        now = time.time()
        is_major = event in self.MAJOR_EVENTS
        metrics_copy = dict(metrics) if isinstance(metrics, dict) else {}

        if not is_major:
            fault_key, cue_text = self._select_instant_cue(event, metrics_copy)
            if not cue_text:
                return False
            if not self._can_speak_cue(fault_key, now):
                return False
            if not self._job_queue.empty():
                return False

        self._ensure_worker()
        job = (event, exercise, metrics_copy, dict(summary) if isinstance(summary, dict) else summary)
        try:
            self._job_queue.put_nowait(job)
            with self._lock:
                self._in_flight = True
            return True
        except queue.Full:
            if not is_major:
                return False
            try:
                self._job_queue.get_nowait()
                self._job_queue.task_done()
            except queue.Empty:
                pass
            try:
                self._job_queue.put_nowait(job)
                with self._lock:
                    self._in_flight = True
                return True
            except queue.Full:
                return False

    def poll_latest_result(self):
        """Drain any completed background results and return only the latest (audio, text)."""
        latest = None
        while True:
            try:
                latest = self._result_queue.get_nowait()
            except queue.Empty:
                break
        return latest

    def _speak_cached(self, text):
        with self._lock:
            cached = self._tts_cache.get(text)
        if cached is not None:
            return cached

        audio = self.tts.speak(text)
        if audio:
            with self._lock:
                self._tts_cache[text] = audio
        return audio

    def _select_instant_cue(self, event, metrics):
        """Return (fault_key, cue_text) for fast mid-set coaching without calling the LLM."""
        if event == "no_pose_detected":
            return "no_pose_detected", INSTANT_COACHING_CUES["no_pose_detected"]

        if event == "framing_warning" or not metrics.get("framing_ok", True):
            msg = metrics.get("framing_message") or INSTANT_COACHING_CUES["framing_warning"]
            return "framing_warning", msg

        active_faults = metrics.get("active_faults")
        if active_faults is not None:
            for fault_key in active_faults:
                cue = INSTANT_COACHING_CUES.get(fault_key)
                if cue:
                    return fault_key, cue
            return None, None

        if "issue" in metrics:
            return "custom_issue", metrics["issue"]
        return None, None

    def _build_llm_summary(self, exercise, metrics, summary):
        payload = {"exercise": exercise}
        if isinstance(summary, dict):
            payload.update(summary)
        stats = metrics.get("stats") if isinstance(metrics, dict) else None
        if isinstance(stats, dict):
            if stats.get("avg_rep_sec") is not None:
                payload["avg_rep_sec"] = stats["avg_rep_sec"]
            if stats.get("avg_primary_metric") is not None:
                payload["avg_primary_angle"] = stats["avg_primary_metric"]
            if stats.get("fault_counts"):
                payload["fault_counts"] = stats["fault_counts"]
        return payload

    def _can_speak_cue(self, fault_key, now):
        with self._lock:
            if now - self.last_spoken_at < self.GLOBAL_GAP_SECONDS:
                return False
            last_for_key = self._last_spoken_by_key.get(fault_key, 0.0)
            if now - last_for_key < self.COOLDOWN_SECONDS:
                return False
            return True

    def process_event(self, event, exercise, metrics, summary=None):
        now = time.time()
        is_major = event in self.MAJOR_EVENTS

        if is_major:
            structured_summary = self._build_llm_summary(exercise, metrics or {}, summary)
            text = self.llm.give_feedback(event, issue=None, summary=structured_summary)
            voice = self.tts.speak(text)
            with self._lock:
                self.last_spoken_at = now
            return voice, text

        fault_key, cue_text = self._select_instant_cue(event, metrics or {})
        if not cue_text:
            return None

        with self._lock:
            if now - self.last_spoken_at < self.GLOBAL_GAP_SECONDS:
                return None
            last_for_key = self._last_spoken_by_key.get(fault_key, 0.0)
            if now - last_for_key < self.COOLDOWN_SECONDS:
                return None
            self.last_spoken_at = now
            self._last_spoken_by_key[fault_key] = now

        voice = self._speak_cached(cue_text)
        return voice, cue_text


def autoplay_audio(audio_bytes):
    if not audio_bytes:
        return

    st.markdown("<style>[data-testid='stAudio'] {display: none;}</style>", unsafe_allow_html=True)
    st.audio(audio_bytes, format="audio/mp3", autoplay=True)
