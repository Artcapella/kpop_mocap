#!/usr/bin/env python3
"""
Refined single-camera dance segmentation → per-move MP4 clips (Rokoko/MoveAI-ready).

Key improvements vs. baseline:
- Uses MediaPipe Pose world landmarks when available (meters) else image coords.
- Fused boundary score: normalized motion energy + weighted audio onset envelope.
- Dynamic beat snapping tolerance (fraction of beat period).
- Robust peak picking with relative threshold + min separation; enforce min/max durations.
- Optional static per-segment crop to keep dancer centered (helps AI mocap).
- No argparse: edit CONFIG variables below.

Requirements:
  pip install mediapipe opencv-python numpy scipy librosa ffmpeg-python soundfile

Tested with Python 3.10+.

Note: You can later swap the heuristic boundary score with a trained TCN model
(Endo et al., 2024) using the exported pose/audio features as input.
"""

from pathlib import Path
import os, math, json, tempfile, glob

import numpy as np
import cv2
from scipy.signal import savgol_filter, find_peaks
import librosa
import ffmpeg  # ffmpeg-python
import mediapipe as mp

# ===========================
# CONFIG — EDIT AS NEEDED
# ===========================
INPUTS = ["videos/*.mp4"]       # list of files or globs; can include directories via "dir/*.mp4"
OUTDIR = "mocap_moves_out"

# Pose extraction
TARGET_FPS = 30.0               # sampling FPS for pose/motion curve
MIN_VIS = 0.5                   # minimum MediaPipe visibility to accept a joint
MODEL_COMPLEXITY = 1            # 0/1/2; 2 is slowest/best
DET_CONF = 0.5
TRACK_CONF = 0.5

# Audio features
AUDIO_SR = 44100
AUDIO_WEIGHT = 0.7              # weight of audio onset in boundary score (0..1+)

# Boundary picking
MIN_SEPARATION = 0.8            # sec between candidate cuts (debounce)
REL_HEIGHT = 0.45               # relative threshold (0..1) for peak height
SNAP_TO_BEAT_FRAC = 0.25        # fraction of beat period for snapping tolerance; 0=off

# Move duration constraints (post-filter)
MIN_MOVE = 1.5                  # sec
MAX_MOVE = 8.0                  # sec

# Optional static crop per segment (helps mocap: keep subject centered & big)
ENABLE_CROP = True
CROP_MARGIN = 0.15              # extra border (15% of bbox size)
OUTPUT_RES = None               # None keeps source; or (1920,1080) to scale

# Encoding
CRF = 18                        # 18–22 good quality; lower = better
PRESET = "veryfast"
AUDIO_BITRATE = "192k"

# Debug
WRITE_MANIFEST = True
SAVE_DEBUG_JSON = True

# ===========================
# Pose utilities
# ===========================

def extract_pose_tracks(video_path, target_fps=30, min_vis=0.5,
                        model_complexity=1, det_conf=0.5, track_conf=0.5):
    """
    Extract per-frame pose landmarks and motion energy.
    Returns:
      times          : (N,) timestamps in seconds (sampled)
      motion_energy  : (N,) L2 velocity of normalized 3D vectorized pose
      meta           : dict with fps, duration, width, height, etc.
      pix_xy         : (N, 33, 2) pixel-space XY per sampled frame (NaN-filled)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / orig_fps if orig_fps > 0 else 0.0

    step = max(1, int(round(orig_fps / target_fps)))
    eff_fps = orig_fps / step

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        enable_segmentation=False,
        min_detection_confidence=det_conf,
        min_tracking_confidence=track_conf
    )
    PL = mp.solutions.pose.PoseLandmark
    LH, RH = PL.LEFT_HIP.value, PL.RIGHT_HIP.value
    LS, RS = PL.LEFT_SHOULDER.value, PL.RIGHT_SHOULDER.value

    prev_vec = None
    energy = []
    times = []
    pix_xy = []    # store per-frame 2D pixel positions for cropping

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step != 0:
            frame_idx += 1
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        # Prepare containers
        vec_for_motion = None
        xy_pixels = np.full((33, 2), np.nan, dtype=np.float32)

        if res.pose_landmarks:
            # Prefer world landmarks if available (meters & camera-agnostic)
            use_world = hasattr(res, "pose_world_landmarks") and (res.pose_world_landmarks is not None)
            if use_world:
                lms = res.pose_world_landmarks.landmark
                pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            else:
                lms = res.pose_landmarks.landmark
                pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)

            # Visibility mask (from image-space landmarks; fallback if unavailable)
            vis = np.array([getattr(p, "visibility", 1.0) for p in (res.pose_landmarks.landmark if res.pose_landmarks else lms)], dtype=np.float32)
            mask = vis >= min_vis

            # Handle NaNs by simple propagation
            if not mask.all() and prev_vec is not None:
                # Fill missing with prev vectorized pose chunk as a crude stabilizer
                pass  # we'll fill after normalization if needed

            # Normalize for motion energy: center at mid-hip, scale by shoulder distance
            mid_hip = (pts[LH] + pts[RH]) / 2.0
            pts_norm = pts - mid_hip
            sh_vec = pts[LS] - pts[RS]
            sh_dist = float(np.linalg.norm(sh_vec)) if np.isfinite(sh_vec).all() else 1.0
            scale = sh_dist if sh_dist > 1e-6 else 1.0
            pts_norm /= scale
            vec = pts_norm.reshape(-1)

            # Backfill NaNs from prev_vec if needed (in normalized space)
            if np.isnan(vec).any() and prev_vec is not None:
                nanmask = np.isnan(vec)
                vec[nanmask] = prev_vec[nanmask]
            elif np.isnan(vec).any():
                vec = np.nan_to_num(vec, nan=0.0)

            vec_for_motion = vec

            # Pixel XY for cropping (use image landmarks if available)
            if res.pose_landmarks:
                ilms = res.pose_landmarks.landmark
                xy_pixels = np.array([[p.x * width, p.y * height] for p in ilms], dtype=np.float32)
                # Invalidate low-visibility points
                xy_pixels[vis < min_vis] = np.nan

        # Motion energy = L2 velocity in normalized space
        if vec_for_motion is None:
            vel = 0.0
            prev_vec = None
        else:
            vel = 0.0 if prev_vec is None else float(np.linalg.norm(vec_for_motion - prev_vec))
            prev_vec = vec_for_motion

        t = frame_idx / orig_fps
        times.append(t)
        energy.append(vel)
        pix_xy.append(xy_pixels)

        frame_idx += 1

    cap.release()
    pose.close()

    times = np.asarray(times, dtype=np.float32)
    energy = np.asarray(energy, dtype=np.float32)
    pix_xy = np.asarray(pix_xy, dtype=np.float32)  # (N,33,2)

    # Smooth motion energy to reduce jitter
    if energy.size >= 11:
        energy = savgol_filter(energy, window_length=11, polyorder=2, mode='interp')

    meta = {
        "orig_fps": float(orig_fps),
        "effective_fps": float(eff_fps),
        "duration": float(duration),
        "frames_total": int(total_frames),
        "width": int(width),
        "height": int(height),
        "sampling_step": int(step),
    }
    return times, energy, meta, pix_xy


# ===========================
# Audio utilities
# ===========================

def extract_audio_features(video_path, tmp_dir, sr=44100):
    """
    Returns: dict with 'times', 'onset_env', 'beat_times', 'tempo'
    """
    wav_path = Path(tmp_dir) / (Path(video_path).stem + "_audio.wav")
    (
        ffmpeg
        .input(str(video_path))
        .output(str(wav_path), ac=1, ar=sr, format='wav', loglevel="error")
        .overwrite_output()
        .run()
    )
    y, sr = librosa.load(str(wav_path), sr=sr, mono=True)
    hop_length = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=hop_length)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
    return {
        "times": times.astype(np.float32),
        "onset_env": onset_env.astype(np.float32),
        "beat_times": beat_times.astype(np.float32),
        "tempo": float(tempo),
    }


# ===========================
# Segmentation logic
# ===========================

def zscore(x, eps=1e-8):
    x = np.asarray(x, dtype=np.float32)
    return (x - np.nanmean(x)) / (np.nanstd(x) + eps)

def build_boundary_score(t_pose, motion_energy, audio_feats, weight_audio=0.7):
    """
    score = z(motion_energy) + weight_audio * z(onset_env aligned to pose times)
    """
    m = zscore(motion_energy)
    a_t = audio_feats["times"]
    a_env = audio_feats["onset_env"]
    if a_env.size >= 11:
        a_env = savgol_filter(a_env, 11, 2, mode='interp')
    a_interp = np.interp(t_pose, a_t, a_env, left=a_env[0], right=a_env[-1])
    a_interp = zscore(a_interp)
    score = m + weight_audio * a_interp
    if score.size >= 21:
        score = savgol_filter(score, 21, 3, mode='interp')
    return score

def pick_boundaries(t, score, min_separation=1.0, rel_height=0.5):
    """
    Peak-pick boundary score using relative threshold and min separation constraint.
    Always includes start(0) and end(t[-1]).
    """
    if len(t) < 3:
        return np.array([0.0, float(t[-1])]) if len(t) else np.array([0.0])
    dt = max(1e-6, float(t[1] - t[0]))
    peak_distance = int(max(1, round(min_separation / dt)))
    smin, smax = float(np.min(score)), float(np.max(score))
    height = smin + rel_height * (smax - smin)
    peaks, _ = find_peaks(score, height=height, distance=peak_distance)
    b_times = t[peaks]
    return np.unique(np.concatenate(([0.0], b_times, [t[-1]]))).astype(np.float32)

def snap_to_beats(boundaries, beat_times, tempo, frac=0.25):
    """
    Snap each boundary to nearest beat if within tol = frac * beat_period.
    """
    if beat_times is None or len(beat_times) == 0 or tempo <= 0 or frac <= 0:
        return boundaries
    beat_period = 60.0 / float(tempo)
    tol = frac * beat_period
    snapped = []
    for b in boundaries:
        idx = np.argmin(np.abs(beat_times - b))
        if abs(float(beat_times[idx] - b)) <= tol:
            snapped.append(float(beat_times[idx]))
        else:
            snapped.append(float(b))
    return np.array(snapped, dtype=np.float32)

def enforce_min_max(boundaries, min_move=1.2, max_move=8.0, video_end=None):
    """
    Merge too-short segments; split too-long segments into near-equal parts.
    """
    if len(boundaries) < 2:
        return boundaries
    b = list(sorted(boundaries))
    # Merge pass
    changed = True
    while changed:
        changed = False
        nb = [b[0]]
        for i in range(1, len(b)):
            if i == len(b)-1:
                nb.append(b[i]); continue
            dur = b[i] - nb[-1]
            if dur < min_move:
                changed = True
                continue  # skip boundary (merge)
            nb.append(b[i])
        b = nb
    # Split pass
    fb = [b[0]]
    for i in range(1, len(b)):
        seg = b[i] - b[i-1]
        if seg > max_move:
            n = int(math.ceil(seg / max_move))
            for k in range(1, n):
                fb.append(float(b[i-1] + k * seg / n))
        fb.append(b[i])
    fb = np.unique(np.array(fb, dtype=np.float32))
    if video_end is not None:
        fb[-1] = float(video_end)
    return fb


# ===========================
# Cropping helpers
# ===========================

def bbox_from_xy(xy):  # xy: (33,2) with NaNs
    valid = xy[~np.isnan(xy).any(axis=1)]
    if valid.size == 0:
        return None
    x0, y0 = valid.min(axis=0)
    x1, y1 = valid.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)

def segment_crop_rect(pix_xy, t_pose, start, end, W, H, margin=0.15, target_aspect=None):
    """
    Compute a static crop rect for [start,end] by union of per-frame pose boxes.
    Returns (x, y, w, h) clamped to frame bounds, optionally adjusted to target_aspect (w/h).
    """
    # frame indices covering [start,end]
    idx0 = int(np.searchsorted(t_pose, start, side="left"))
    idx1 = int(np.searchsorted(t_pose, end, side="right"))
    rects = []
    for i in range(idx0, min(idx1, len(pix_xy))):
        bb = bbox_from_xy(pix_xy[i])
        if bb:
            rects.append(bb)
    if not rects:
        return None
    rects = np.array(rects, dtype=np.float32)  # (n,4) x0,y0,x1,y1
    x0 = float(np.nanmin(rects[:,0])); y0 = float(np.nanmin(rects[:,1]))
    x1 = float(np.nanmax(rects[:,2])); y1 = float(np.nanmax(rects[:,3]))
    # margin
    w = x1 - x0; h = y1 - y0
    cx = (x0 + x1)/2; cy = (y0 + y1)/2
    w *= (1 + 2*margin); h *= (1 + 2*margin)
    # adjust aspect if requested
    if target_aspect is not None and w > 1e-3 and h > 1e-3:
        cur_aspect = w / h
        if cur_aspect < target_aspect:
            # widen
            w = h * target_aspect
        else:
            # taller
            h = w / target_aspect
    # clamp to frame
    x0 = max(0.0, cx - w/2); y0 = max(0.0, cy - h/2)
    x1 = min(float(W), cx + w/2); y1 = min(float(H), cy + h/2)
    w = x1 - x0; h = y1 - y0
    if w < 16 or h < 16:
        return None
    return (x0, y0, w, h)


# ===========================
# FFmpeg cutting
# ===========================

def cut_clip_ffmpeg(src, start, end, dst, crop_rect=None, out_res=None,
                    crf=18, preset="veryfast", audio_bitrate="192k"):
    """
    Cut [start,end] to dst using re-encode (precise) H.264/AAC with optional crop/scale.
    """
    duration = max(0.0, float(end) - float(start))
    if duration <= 0:
        return
    iargs = {'ss': max(0.0, float(start))}
    stream = ffmpeg.input(str(src), **iargs)
    vf = []
    if crop_rect is not None:
        x, y, w, h = crop_rect
        vf.append(f"crop={int(w)}:{int(h)}:{int(x)}:{int(y)}")
    if out_res:
        W, H = map(int, out_res)
        vf.append(f"scale={W}:{H}:flags=lanczos")
    out = (
        stream
        .output(str(dst),
                t=duration,
                vcodec='libx264',
                pix_fmt='yuv420p',
                preset=preset,
                crf=crf,
                vf=",".join(vf) if vf else None,
                acodec='aac',
                audio_bitrate=audio_bitrate,
                movflags='+faststart',
                loglevel="error")
        .overwrite_output()
    )
    out.run()


# ===========================
# Orchestration
# ===========================

def process_video(path, outdir):
    path = Path(path)
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)

    # 1) Pose tracks + motion energy
    t_pose, motion, meta, pix_xy = extract_pose_tracks(
        path,
        target_fps=TARGET_FPS,
        min_vis=MIN_VIS,
        model_complexity=MODEL_COMPLEXITY,
        det_conf=DET_CONF,
        track_conf=TRACK_CONF
    )

    # 2) Audio features
    with tempfile.TemporaryDirectory() as tmpd:
        audio = extract_audio_features(path, tmpd, sr=AUDIO_SR)

    # 3) Boundary score & candidate cuts
    score = build_boundary_score(t_pose, motion, audio, weight_audio=AUDIO_WEIGHT)
    boundaries = pick_boundaries(t_pose, score, min_separation=MIN_SEPARATION, rel_height=REL_HEIGHT)

    # 4) Beat snapping (dynamic tolerance)
    boundaries = snap_to_beats(boundaries, audio["beat_times"], audio["tempo"], frac=SNAP_TO_BEAT_FRAC)

    # 5) Enforce min/max move durations
    boundaries = enforce_min_max(boundaries, MIN_MOVE, MAX_MOVE, video_end=t_pose[-1])

    # 6) Export clips (+ optional static crop)
    aspect = None
    if OUTPUT_RES:
        aspect = OUTPUT_RES[0] / OUTPUT_RES[1]
    manifest = []
    for i in range(len(boundaries)-1):
        start = float(boundaries[i]); end = float(boundaries[i+1])
        if end - start < MIN_MOVE:
            continue
        crop_rect = None
        if ENABLE_CROP:
            crop_rect = segment_crop_rect(
                pix_xy, t_pose, start, end, meta["width"], meta["height"],
                margin=CROP_MARGIN, target_aspect=aspect
            )
        out_name = f"{path.stem}_move_{i+1:02d}_{start:.2f}-{end:.2f}.mp4"
        dst = outdir / out_name
        cut_clip_ffmpeg(path, start, end, dst,
                        crop_rect=crop_rect, out_res=OUTPUT_RES,
                        crf=CRF, preset=PRESET, audio_bitrate=AUDIO_BITRATE)
        manifest.append({"clip": out_name, "start": start, "end": end, "duration": round(end-start,3)})

    # 7) Save manifest/debug
    if WRITE_MANIFEST or SAVE_DEBUG_JSON:
        dbg = {
            "video": str(path),
            "meta": meta,
            "params": {
                "TARGET_FPS": TARGET_FPS,
                "AUDIO_WEIGHT": AUDIO_WEIGHT,
                "MIN_SEPARATION": MIN_SEPARATION,
                "REL_HEIGHT": REL_HEIGHT,
                "SNAP_TO_BEAT_FRAC": SNAP_TO_BEAT_FRAC,
                "MIN_MOVE": MIN_MOVE, "MAX_MOVE": MAX_MOVE,
                "ENABLE_CROP": ENABLE_CROP, "OUTPUT_RES": OUTPUT_RES,
            },
            "boundaries": list(map(float, boundaries))
        }
        (outdir / f"{path.stem}_manifest.json").write_text(json.dumps({"manifest": manifest, "debug": dbg}, indent=2))

    print(f"[OK] {path.name}: wrote {len(manifest)} moves to {outdir}")
    return manifest


def expand_inputs(patterns):
    files = []
    for pat in patterns:
        for p in glob.glob(pat):
            pp = Path(p)
            if pp.is_dir():
                files.extend(str(x) for x in pp.glob("*.mp4"))
            else:
                files.append(str(pp))
    return sorted(set(files))


def main():
    files = expand_inputs(INPUTS)
    if not files:
        raise SystemExit("No MP4 files found in INPUTS patterns.")
    os.makedirs(OUTDIR, exist_ok=True)
    for vid in files:
        process_video(vid, OUTDIR)


if __name__ == "__main__":
    main()
