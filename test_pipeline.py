"""Standalone smoke test: run the detection pipeline on a video without Streamlit."""
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from model import MEDIAPIPE_LANDMARK_IDS, load_checkpoint, predict_window

TASK_MODEL_PATH = Path(__file__).parent / "pose_landmarker_heavy.task"
CKPT_PATH = Path(__file__).parent / "models" / "sample_lstm_uniform_seed0.pt"
WINDOW_SEC = 1.2
STRIDE_SEC = 0.3
CONF_THRESHOLD = 0.60


class PoseDetector:
    def __init__(self, task_model_path):
        self.legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
        if self.legacy:
            self.pose = mp.solutions.pose.Pose(
                static_image_mode=False, model_complexity=1,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
        else:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            opts = vision.PoseLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(task_model_path)),
                running_mode=vision.RunningMode.VIDEO)
            self.pose = vision.PoseLandmarker.create_from_options(opts)

    def __call__(self, rgb, ts_ms):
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


def main(video_path: str):
    pose = PoseDetector(TASK_MODEL_PATH)
    model, classes, T_out = load_checkpoint(CKPT_PATH)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"video: {video_path}, fps={fps:.1f}, frames={n_total}")

    kpts_list, vis_list = [], []
    frame_idx = 0
    detected_count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts_ms = (frame_idx / fps) * 1000.0
        landmarks = pose(rgb, ts_ms)
        kpts = np.zeros((13, 2), dtype=np.float32)
        vis = np.zeros(13, dtype=np.float32)
        if landmarks is not None:
            detected_count += 1
            h, w = frame.shape[:2]
            for i, mp_idx in enumerate(MEDIAPIPE_LANDMARK_IDS):
                lm = landmarks[mp_idx]
                kpts[i] = (lm.x * w, lm.y * h)
                vis[i] = lm.visibility
        kpts_list.append(kpts)
        vis_list.append(vis)
        frame_idx += 1
    cap.release()

    print(f"pose detected on {detected_count}/{frame_idx} frames")
    kpts_seq = np.stack(kpts_list)
    vis_seq = np.stack(vis_list)

    win = max(8, int(WINDOW_SEC * fps))
    stride = max(1, int(STRIDE_SEC * fps))
    n = len(kpts_seq)
    print(f"window={win} frames, stride={stride} frames")

    results = []
    for start in range(0, max(1, n - win + 1), stride):
        end = min(n, start + win)
        if end - start < 8:
            continue
        kpts_w = kpts_seq[start:end]
        vis_w = vis_seq[start:end]
        if vis_w.mean() < 0.3:
            continue
        pred_idx, probs = predict_window(model, kpts_w, vis_w, T_out)
        conf = float(probs[pred_idx])
        cls_name = classes[pred_idx]
        t_start, t_end = start / fps, end / fps
        results.append((t_start, t_end, cls_name, conf))
        flag = "  <-- ABOVE THRESHOLD" if conf >= CONF_THRESHOLD else ""
        print(f"  [{t_start:5.2f}s-{t_end:5.2f}s] {cls_name:10s} conf={conf:.3f}{flag}")

    above = [r for r in results if r[3] >= CONF_THRESHOLD]
    print(f"\n{len(above)}/{len(results)} windows above {CONF_THRESHOLD} threshold")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "videos/testj2.mp4")
