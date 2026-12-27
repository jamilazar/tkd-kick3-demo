"""Streamlit demo: upload a video, detect front/roundhouse/axe kicks using
the TKD-Kick3 LSTM checkpoint, highlight the person and show the kick name
+ confidence on frames where the model is confident.

Model/data: TKD-Kick3 (Zenodo 10.5281/zenodo.20390892, CC BY 4.0).
Only 3 kick classes are known (front, roundhouse, axe) -- anything else
(side/back/hook/standing) is left unlabeled by design.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st

from model import HEAD, LA, LH, LS, MEDIAPIPE_LANDMARK_IDS, RA, RH, RS, load_checkpoint, predict_window

CKPT_PATH = Path(__file__).parent / "models" / "sample_lstm_uniform_seed0.pt"
TASK_MODEL_PATH = Path(__file__).parent / "pose_landmarker_heavy.task"
WINDOW_SEC = 1.2
STRIDE_SEC = 0.3
CONF_THRESHOLD = 0.70
# Leg-raise check, in torso lengths. The classifier always picks one of its 3
# kicks, even for someone standing still, so a raised leg is required first.
KICK_MIN_HEIGHT = -0.2  # foot must reach this height relative to the hips
KICK_MIN_SPREAD = 0.35  # one foot this much higher than the other = leg is up
CLASS_COLORS = {
    "front": (255, 80, 80),
    "roundhouse": (80, 180, 255),
    "axe": (255, 200, 60),
}
HOLD_SEC = 2.0  # keep the name and score on screen this long after the kick
MERGE_GAP_SEC = 0.15  # leg raises closer than this are one kick (tracking dropouts)
BOX_SMOOTH_SEC = 0.6  # average the box over this time so it doesn't shake

# Names shown to the user; the keys are the model's own class names.
KICK_NAMES = {
    "front": "Ap Chagi",
    "roundhouse": "Dollyo Chagi",
    "axe": "Naeryeo Chagi",
}

MODE_DETECT = "Kick detection"
MODE_POSE = "Body movement"

# MediaPipe landmark pairs to connect, with a BGR color per body part
SKELETON = {
    "head": ((200, 200, 200), [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5),
                               (5, 6), (6, 8), (9, 10)]),
    "torso": ((255, 255, 255), [(11, 12), (11, 23), (12, 24), (23, 24)]),
    "arms": ((0, 200, 255), [(11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
                             (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20)]),
    "legs": ((80, 220, 80), [(23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
                             (24, 26), (26, 28), (28, 30), (28, 32), (30, 32)]),
}

st.set_page_config(page_title="Taekwondo Kick Detector", layout="wide")
st.title("Taekwondo Kick Detector")
st.caption(
    "Upload a video of a kick and see its name. Recognized kicks: "
    "Ap Chagi (front kick), Dollyo Chagi (roundhouse kick) and "
    "Naeryeo Chagi (axe kick). The result is automatic and can sometimes be wrong."
)


@st.cache_resource
def get_model():
    return load_checkpoint(CKPT_PATH)


class PoseDetector:
    """Wraps legacy mp.solutions.pose, or the Tasks API as a fallback."""

    def __init__(self, task_model_path: Path):
        self.legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
        if self.legacy:
            self.pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision

            opts = vision.PoseLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(task_model_path)),
                running_mode=vision.RunningMode.VIDEO,
            )
            self.pose = vision.PoseLandmarker.create_from_options(opts)

    def __call__(self, rgb, ts_ms):
        """Return list of 33 landmarks [x,y,z,visibility] (normalized x,y) or None."""
        if self.legacy:
            res = self.pose.process(rgb)
            if not res.pose_landmarks:
                return None
            return res.pose_landmarks.landmark
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.pose.detect_for_video(img, int(ts_ms))
        if not res.pose_landmarks:
            return None
        return res.pose_landmarks[0]

    def close(self):
        self.pose.close()


@st.cache_data(show_spinner=False, max_entries=3)
def extract_pose_sequence(video_bytes: bytes, suffix: str):
    """Return all 33 landmarks (pixels) and visibilities per frame, plus the fps.

    This is the slow step. It is cached so both modes can share it.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / f"input{suffix}"
        path.write_bytes(video_bytes)
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        # One detector per video: it tracks across frames and requires increasing
        # timestamps, so it must not be shared between videos or reruns.
        pose = PoseDetector(TASK_MODEL_PATH)
        kpts_list = []
        vis_list = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            landmarks = pose(rgb, len(kpts_list) / fps * 1000.0)
            kpts = np.zeros((33, 2), dtype=np.float32)
            vis = np.zeros(33, dtype=np.float32)
            if landmarks is not None:
                for i, lm in enumerate(landmarks):
                    kpts[i] = (lm.x * w, lm.y * h)
                    vis[i] = lm.visibility
            kpts_list.append(kpts)
            vis_list.append(vis)
        cap.release()
        pose.close()
    if not kpts_list:
        raise ValueError("No frames could be read from this video.")
    return np.stack(kpts_list), np.stack(vis_list), fps


def find_kicks(kpts_seq, vis_seq, fps):
    """Return [start, end) frame ranges where one leg is raised to about hip height."""
    hip_y = kpts_seq[:, [LH, RH], 1].mean(axis=1)
    shoulder_y = kpts_seq[:, [LS, RS], 1].mean(axis=1)
    seen = (vis_seq[:, [LS, RS, LH, RH]].min(axis=1) >= 0.5) & (
        vis_seq[:, [LA, RA]].min(axis=1) >= 0.3
    )
    if not seen.any():
        return []
    # Torso length around each frame (not over the whole video), so that camera
    # zoom or the person moving closer doesn't distort the measurement.
    lengths = np.abs(hip_y - shoulder_y)
    half = max(1, int(fps / 2))
    torso = np.ones(len(lengths), dtype=np.float32)
    for t in np.flatnonzero(seen):
        lo, hi = max(0, t - half), t + half + 1
        torso[t] = max(float(np.median(lengths[lo:hi][seen[lo:hi]])), 1.0)

    # Image y grows downwards, so hip - ankle is the foot height above the hips.
    height = (hip_y[:, None] - kpts_seq[:, [LA, RA], 1]) / torso[:, None]
    leg_up = seen & (np.abs(height[:, 0] - height[:, 1]) >= KICK_MIN_SPREAD)
    high = seen & (height.max(axis=1) >= KICK_MIN_HEIGHT)

    # Fill short gaps where the foot was lost for a few frames
    up_idx = np.flatnonzero(leg_up)
    for a, b in zip(up_idx[:-1], up_idx[1:]):
        if b - a <= MERGE_GAP_SEC * fps:
            leg_up[a:b] = True

    kicks = []
    start = None
    for t in range(len(leg_up) + 1):
        up = t < len(leg_up) and leg_up[t]
        if up and start is None:
            start = t
        elif not up and start is not None:
            # 3+ high frames, so a single-frame pose glitch doesn't count
            if (high[start:t]).sum() >= 3:
                kicks.append((start, t))
            start = None
    return kicks


def classify_windows(kpts_seq, vis_seq, fps):
    """Label each recognized kick with one name and its best score.

    The label stays for HOLD_SEC after the kick, or until the next kick starts.
    """
    n = len(kpts_seq)
    per_frame_pred = [None] * n  # (class_name, confidence) or None
    kicks = find_kicks(kpts_seq, vis_seq, fps)
    if not kicks:
        return per_frame_pred

    model, classes, T_out = get_model()
    win = max(8, int(WINDOW_SEC * fps))
    stride = max(1, int(STRIDE_SEC * fps))

    for i, (kick_start, kick_end) in enumerate(kicks):
        # Stay between the neighboring kicks, so each one is judged on its own
        lo = kicks[i - 1][1] if i > 0 else 0
        hi = kicks[i + 1][0] if i + 1 < len(kicks) else n
        mid = (kick_start + kick_end) // 2
        best = None
        for start in range(lo, max(lo + 1, hi - win + 1), stride):
            end = min(hi, start + win)
            # The window must contain the middle of the kick
            if end - start < 8 or not start <= mid < end:
                continue
            pred_idx, probs = predict_window(
                model, kpts_seq[start:end], vis_seq[start:end], T_out
            )
            conf = float(probs[pred_idx])
            if best is None or conf > best[1]:
                best = (classes[pred_idx], conf)
        if best is not None and best[1] > CONF_THRESHOLD:
            for t in range(kick_start, min(hi, kick_end + int(HOLD_SEC * fps))):
                per_frame_pred[t] = best
    return per_frame_pred


def smooth_boxes(kpts_seq, vis_seq, fps):
    """Return a steady (x0, y0, x1, y1) box per frame, or None if nobody is seen."""
    n = len(kpts_seq)
    boxes = np.full((n, 4), np.nan)
    for t in range(n):
        pts = kpts_seq[t][vis_seq[t] >= 0.5]
        if len(pts):
            boxes[t] = [*(pts.min(axis=0) - 20), *(pts.max(axis=0) + 20)]
            # The highest head point is the nose, so add room for the whole head
            # (about the nose-to-shoulder distance) to keep the label off the face.
            if vis_seq[t][[HEAD, LS, RS]].min() >= 0.5:
                nose_y = kpts_seq[t][HEAD, 1]
                shoulder_y = kpts_seq[t][[LS, RS], 1].mean()
                boxes[t][1] = min(boxes[t][1], nose_y - abs(shoulder_y - nose_y))
    found = np.flatnonzero(~np.isnan(boxes[:, 0]))
    if len(found) == 0:
        return None
    half = max(1, int(BOX_SMOOTH_SEC * fps / 2))
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    out = np.empty_like(boxes)
    for c in range(4):
        filled = np.interp(np.arange(n), found, boxes[found, c])
        out[:, c] = np.convolve(np.pad(filled, half, mode="edge"), kernel, mode="valid")
    return out.astype(int)


def draw_overlay(frame, box, label):
    out = frame.copy()
    if label is not None and box is not None:
        cls_name, conf = label
        color = CLASS_COLORS.get(cls_name, (0, 255, 0))
        x0, y0, x1, y1 = map(int, box)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 3)
        text = f"{KICK_NAMES.get(cls_name, cls_name)} {conf * 100:.0f}%"
        # Scale the text with the video so it stays readable at any resolution
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.6, min(out.shape[:2]) / 1080 * 1.8)
        thick = max(2, round(scale * 2))
        (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thick)
        pad = text_h // 2
        label_h = text_h + 2 * pad
        # Keep the label inside the frame
        lx = max(0, min(x0, out.shape[1] - text_w - 2 * pad))
        ly = max(label_h, y0)
        cv2.rectangle(out, (lx, ly - label_h), (lx + text_w + 2 * pad, ly), color, -1)
        cv2.putText(out, text, (lx + pad, ly - pad), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    return out


def draw_skeleton(frame, kpts, vis):
    out = frame.copy()
    thick = max(2, round(min(out.shape[:2]) / 1080 * 6))
    pts = [tuple(map(int, p)) for p in kpts]
    for color, pairs in SKELETON.values():
        for a, b in pairs:
            if vis[a] >= 0.5 and vis[b] >= 0.5:
                cv2.line(out, pts[a], pts[b], color, thick, cv2.LINE_AA)
    for i, pt in enumerate(pts):
        if vis[i] >= 0.5:
            cv2.circle(out, pt, thick, (0, 0, 255), -1, cv2.LINE_AA)
    return out


def to_browser_mp4(src: Path, dst: Path) -> Path:
    """Re-encode to H.264, since browsers can't play OpenCV's mp4v output."""
    if shutil.which("ffmpeg") is None:
        st.warning("The video may not play on this page, but you can still download it.")
        return src
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
            # H.264 with yuv420p needs even dimensions
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst),
        ],
        check=True,
    )
    return dst


@st.cache_data(show_spinner=False, max_entries=4)
def process_video(video_bytes: bytes, suffix: str, mode: str):
    """Return (output mp4 bytes, detected class names) for the chosen mode."""
    kpts_all, vis_all, fps = extract_pose_sequence(video_bytes, suffix)
    n = len(kpts_all)
    detected = []
    if mode == MODE_DETECT:
        # The classifier uses 13 of the 33 landmarks
        kpts_seq = kpts_all[:, MEDIAPIPE_LANDMARK_IDS]
        vis_seq = vis_all[:, MEDIAPIPE_LANDMARK_IDS]
        per_frame_pred = classify_windows(kpts_seq, vis_seq, fps)
        boxes = smooth_boxes(kpts_seq, vis_seq, fps)
        detected = sorted({p[0] for p in per_frame_pred if p is not None})

    with tempfile.TemporaryDirectory() as tmp_dir:
        in_path = Path(tmp_dir) / f"input{suffix}"
        out_path = Path(tmp_dir) / "annotated.mp4"
        in_path.write_bytes(video_bytes)
        cap = cv2.VideoCapture(str(in_path))
        writer = None
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
            if mode == MODE_DETECT:
                box = None if boxes is None else boxes[i]
                writer.write(draw_overlay(frame, box, per_frame_pred[i]))
            else:
                writer.write(draw_skeleton(frame, kpts_all[i], vis_all[i]))
        cap.release()
        if writer is not None:
            writer.release()
        playable = to_browser_mp4(out_path, Path(tmp_dir) / "annotated_h264.mp4")
        return playable.read_bytes(), detected


uploaded = st.file_uploader("1. Upload a video", type=["mp4", "mov", "avi", "mkv"])
mode = st.radio(
    "2. Choose what to show",
    [MODE_DETECT, MODE_POSE],
    captions=[
        "Shows the name of the kick on the video",
        "Draws lines on the arms, legs and body, without naming the kick",
    ],
    horizontal=True,
)
convert = st.button("3. Convert video", type="primary", disabled=uploaded is None)

if uploaded is not None:
    name = Path(uploaded.name)
    # Remember what was converted: a button is only "pressed" for one run, and
    # clicking download starts a new run.
    request = (uploaded.file_id, mode)
    if convert:
        st.session_state.converted = request

    if st.session_state.get("converted") == request:
        with st.spinner("Converting the video..."):
            try:
                video_out, detected = process_video(uploaded.getvalue(), name.suffix, mode)
            except ValueError:  # no readable frames
                st.error("This video could not be opened. Please try another file.")
                st.stop()

        if mode == MODE_DETECT:
            if detected:
                st.success(f"Kick found: {', '.join(KICK_NAMES.get(c, c) for c in detected)}")
            else:
                st.info(
                    "No Ap Chagi, Dollyo Chagi or Naeryeo Chagi was recognized "
                    "in this video."
                )

        # Limit the player by height so portrait videos fit on screen.
        st.html(
            """<style>
            video[data-testid="stVideo"] {
                width: auto; max-width: 100%; max-height: 60vh;
                display: block; margin: 0 auto;
            }
            </style>"""
        )
        st.video(video_out)
        st.download_button(
            "Download video",
            video_out,
            file_name=f"{name.stem}_{'kicks' if mode == MODE_DETECT else 'body'}.mp4",
            mime="video/mp4",
        )
    else:
        st.info("Click **Convert video** to start.")
