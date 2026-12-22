# kpop_mocap

**Turns full-length dance videos into clean, single-move clips for AI motion capture.**

## The problem

AI mocap tools such as Rokoko and Move AI work best on short clips with one centered performer. Cutting a full routine into moves by hand means scrubbing for every transition, trimming on the beat and reframing each clip. This script automates the whole pass from ordinary single-camera footage.

## Technical highlights

- **Audio-visual boundary detection:** fuses body-motion energy with the music's onset strength. Both signals are z-scored, aligned to one timeline and combined into a single score for where one move ends and the next begins.
- **Normalized 3D motion signal:** uses MediaPipe world landmarks, centers them on the hips and scales by shoulder width, so distance from the camera has less effect on the score.
- **Tempo-aware cutting:** snaps each cut to the nearest beat, with a tolerance that scales to the song's tempo.
- **Robust segmentation:** Savitzky-Golay smoothing, relative-height peak picking, and merge/split passes that target clips of 1.5 to 8 seconds.
- **Automatic reframing:** combines the dancer's per-frame bounding boxes into one stable crop for each clip.
- **Reproducible output:** writes a JSON manifest with cut points, parameters and video metadata for every run.

## How it works

```mermaid
flowchart LR
    V[Dance video] --> P[Pose tracking] --> M[Motion energy]
    V --> A[Audio extraction] --> O[Onsets and beats]
    M --> S[Boundary score]
    O --> S
    S --> B[Peak picking and beat snapping] --> C[Crop and export] --> F[MP4 clips and manifest]
```

## Tech stack

| Area | Tools |
| --- | --- |
| Computer vision | MediaPipe Pose, OpenCV |
| Audio analysis | librosa |
| Signal processing | NumPy, SciPy |
| Video export | FFmpeg (H.264/AAC) |
| Language | Python 3.10+ |

## Run it

Requires the [FFmpeg](https://ffmpeg.org/) command-line tool.

```bash
pip install mediapipe opencv-python numpy scipy librosa ffmpeg-python soundfile
mkdir videos   # add your .mp4 files here
python cutup_mv.py
```

Clips and manifests are saved to `mocap_moves_out/`. Settings are at the top of `cutup_mv.py`.
