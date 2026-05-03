import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from tracknet import BallTrackerNet


MODEL_WIDTH = 640
MODEL_HEIGHT = 360


def select_device(device):
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(path_model, device):
    model = BallTrackerNet(input_channels=9, out_channels=256)
    state_dict = torch.load(path_model, map_location="cpu")
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def build_input(frame, prev_frame, preprev_frame, device):
    img = cv2.resize(frame, (MODEL_WIDTH, MODEL_HEIGHT))
    img_prev = cv2.resize(prev_frame, (MODEL_WIDTH, MODEL_HEIGHT))
    img_preprev = cv2.resize(preprev_frame, (MODEL_WIDTH, MODEL_HEIGHT))
    imgs = np.concatenate((img, img_prev, img_preprev), axis=2)
    imgs = imgs.astype(np.float32) / 255.0
    imgs = np.rollaxis(imgs, 2, 0)
    inp = np.expand_dims(imgs, axis=0)
    return torch.from_numpy(inp).float().to(device)


def postprocess(feature_map, prev_pred, frame_width, frame_height, max_jump_heatmap=40):
    scale_x = frame_width / MODEL_WIDTH
    scale_y = frame_height / MODEL_HEIGHT
    max_dist = max_jump_heatmap * max(scale_x, scale_y)

    feature_map *= 255
    feature_map = feature_map.reshape((MODEL_HEIGHT, MODEL_WIDTH)).astype(np.uint8)
    _, heatmap = cv2.threshold(feature_map, 127, 255, cv2.THRESH_BINARY)
    circles = cv2.HoughCircles(
        heatmap,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=1,
        param1=50,
        param2=2,
        minRadius=2,
        maxRadius=7,
    )

    if circles is None:
        return None, None

    for circle in circles[0]:
        x = circle[0] * scale_x
        y = circle[1] * scale_y
        if prev_pred[0] is None:
            return x, y
        dist = np.linalg.norm(np.array((x, y)) - np.array(prev_pred))
        if dist < max_dist:
            return x, y

    return None, None


def detect_ball(model, frame, prev_frame, preprev_frame, prev_pred, device, max_jump_heatmap):
    frame_height, frame_width = frame.shape[:2]
    inp = build_input(frame, prev_frame, preprev_frame, device)
    with torch.no_grad():
        out = model(inp)
    output = out.argmax(dim=1).detach().cpu().numpy()
    return postprocess(output, prev_pred, frame_width, frame_height, max_jump_heatmap)


def draw_ball(frame, point, trace_points, draw_trace=True, draw_label=True):
    if point[0] is None or point[1] is None:
        return frame

    x, y = int(point[0]), int(point[1])
    if draw_trace:
        for trace_point in trace_points:
            if trace_point[0] is not None and trace_point[1] is not None:
                tx, ty = int(trace_point[0]), int(trace_point[1])
                frame = cv2.circle(frame, (tx, ty), radius=3, color=(0, 255, 0), thickness=2)

    frame = cv2.circle(frame, (x, y), radius=6, color=(0, 255, 0), thickness=2)
    if draw_label:
        frame = cv2.putText(
            frame,
            "ball",
            org=(x + 8, y + 8),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.8,
            thickness=2,
            color=(0, 255, 0),
        )
    return frame


def open_writer(path_output_video, fps, frame_width, frame_height, fourcc_name):
    Path(path_output_video).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
    writer = cv2.VideoWriter(str(path_output_video), fourcc, fps, (frame_width, frame_height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open output video for writing: {path_output_video}")
    return writer


def track_video(args):
    device = select_device(args.device)
    print(f"device: {device}")
    model = load_model(args.path_ball_track_model, device)

    cap = cv2.VideoCapture(str(args.path_input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {args.path_input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ret, preprev_frame = cap.read()
    if not ret:
        raise RuntimeError("Input video has no frames")

    frame_height, frame_width = preprev_frame.shape[:2]
    writer = open_writer(args.path_output_video, fps, frame_width, frame_height, args.fourcc)

    csv_file = None
    csv_writer = None
    if args.path_output_csv:
        Path(args.path_output_csv).parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(args.path_output_csv, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "x", "y"])

    max_frames = args.max_frames if args.max_frames and args.max_frames > 0 else None
    total = min(frame_count, max_frames) if max_frames and frame_count > 0 else frame_count or None

    trace_points = deque(maxlen=args.trace)
    prev_pred = [None, None]
    frames_written = 0
    detections = 0

    try:
        writer.write(preprev_frame)
        if csv_writer:
            csv_writer.writerow([0, "", ""])
        frames_written += 1

        if max_frames and frames_written >= max_frames:
            return frames_written, detections

        ret, prev_frame = cap.read()
        if ret:
            writer.write(prev_frame)
            if csv_writer:
                csv_writer.writerow([1, "", ""])
            frames_written += 1
        else:
            return frames_written, detections

        progress = tqdm(total=total, initial=frames_written, unit="frame")
        frame_idx = 2
        while True:
            if max_frames and frames_written >= max_frames:
                break

            ret, frame = cap.read()
            if not ret:
                break

            point = detect_ball(
                model,
                frame,
                prev_frame,
                preprev_frame,
                prev_pred,
                device,
                args.max_jump_heatmap,
            )
            prev_pred = [point[0], point[1]]
            trace_points.append(point)
            if point[0] is not None and point[1] is not None:
                detections += 1

            frame_out = draw_ball(
                frame.copy(),
                point,
                trace_points,
                draw_trace=not args.no_trace,
                draw_label=not args.no_label,
            )
            writer.write(frame_out)
            if csv_writer:
                csv_writer.writerow([
                    frame_idx,
                    "" if point[0] is None else round(float(point[0]), 3),
                    "" if point[1] is None else round(float(point[1]), 3),
                ])

            preprev_frame = prev_frame
            prev_frame = frame
            frame_idx += 1
            frames_written += 1
            progress.update(1)

        progress.close()
    finally:
        cap.release()
        writer.release()
        if csv_file:
            csv_file.close()

    return frames_written, detections


def parse_args():
    parser = argparse.ArgumentParser(description="Run TrackNet ball tracking only.")
    parser.add_argument(
        "--path_ball_track_model",
        default="weights/tracknet_ball.pt",
        help="Path to pretrained TrackNet ball model.",
    )
    parser.add_argument(
        "--path_input_video",
        default="inputs/4_21 tennis_first_5min.MOV",
        help="Path to input video.",
    )
    parser.add_argument(
        "--path_output_video",
        default="outputs/4_21_tennis_first_5min_ball_tracked.mp4",
        help="Path to output video with ball markings.",
    )
    parser.add_argument(
        "--path_output_csv",
        default=None,
        help="Optional path to write frame,x,y detections as CSV.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--trace", type=int, default=7, help="Number of recent frames to draw in trace.")
    parser.add_argument("--max_jump_heatmap", type=float, default=40)
    parser.add_argument("--fourcc", default="mp4v", help="FourCC for output video.")
    parser.add_argument("--max_frames", type=int, default=None, help="Optional frame limit for smoke tests.")
    parser.add_argument("--no_trace", action="store_true")
    parser.add_argument("--no_label", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    frames, detections = track_video(args)
    print(f"wrote {frames} frames to {args.path_output_video}")
    print(f"ball detections: {detections}")
