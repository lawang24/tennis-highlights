# Tennis Video Tools

Simple commands for running ball tracking and pose estimation.

## Setup

Install the project environment with uv:

```bash
uv sync
```

## Ball Tracking

This uses `track_ball.py` and the TrackNet weights at `weights/tracknet_ball.pt`.

Run ball tracking on the 5 minute input video:

```bash
uv run python track_ball.py \
  --path_input_video "inputs/4_21 tennis_first_5min.MOV" \
  --path_output_video "outputs/4_21_tennis_first_5min_ball_tracked.mp4" \
  --path_output_csv "outputs/4_21_tennis_first_5min_ball_track.csv" \
  --device mps
```

Use `--device cpu` if MPS has issues.

For a quick smoke test, add:

```bash
--max_frames 120
```

## Pose Estimation

This uses `pose_pipeline.py` and Ultralytics YOLO pose.

Run pose estimation on the 5 minute input video:

```bash
uv run python pose_pipeline.py \
  --path_input_video "inputs/4_21 tennis_first_5min.MOV" \
  --path_output_video "outputs/4_21_tennis_first_5min_pose.mp4" \
  --path_pose_model yolo26n-pose.pt \
  --imgsz 640 \
  --device mps
```

The first run downloads the YOLO pose weights.

For higher quality, use the larger model and image size:

```bash
uv run python pose_pipeline.py \
  --path_input_video "inputs/4_21 tennis_first_5min.MOV" \
  --path_output_video "outputs/4_21_tennis_first_5min_pose_hq.mp4" \
  --path_pose_model yolo26x-pose.pt \
  --imgsz 1280 \
  --device mps
```

The high quality command is much slower.
