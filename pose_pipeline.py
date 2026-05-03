import argparse
from pathlib import Path

import cv2
import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - convenience fallback for minimal envs.
    tqdm = None


DEFAULT_POSE_MODEL = "yolo26x-pose.pt"

COCO_SKELETON = (
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
)

LIMB_COLORS = (
    (0, 180, 255),
    (0, 180, 255),
    (255, 140, 0),
    (255, 140, 0),
    (80, 220, 80),
    (80, 220, 80),
    (80, 220, 80),
    (80, 220, 80),
    (0, 220, 255),
    (0, 220, 255),
    (255, 100, 180),
    (255, 100, 180),
    (220, 220, 220),
    (220, 220, 220),
    (220, 220, 220),
    (220, 220, 220),
)

JOINT_COLOR = (255, 255, 255)
BOX_COLOR = (40, 240, 240)


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def threshold_float(value):
    value = float(value)
    if value < 0.0 or value > 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def parse_args():
    parser = argparse.ArgumentParser(
        description="Annotate a tennis video with YOLO pose-estimation skeletons."
    )
    parser.add_argument("--path_input_video", required=True, help="Path to the input video.")
    parser.add_argument("--path_output_video", required=True, help="Path for the annotated output video.")
    parser.add_argument(
        "--path_pose_model",
        default=DEFAULT_POSE_MODEL,
        help="Ultralytics YOLO pose model path or model name.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device, e.g. auto, cpu, 0, cuda:0, or mps.",
    )
    parser.add_argument("--imgsz", type=positive_int, default=1280, help="YOLO inference image size.")
    parser.add_argument("--conf", type=threshold_float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--iou", type=threshold_float, default=0.7, help="NMS IoU threshold.")
    parser.add_argument(
        "--keypoint_conf",
        type=threshold_float,
        default=0.25,
        help="Minimum keypoint confidence for drawing joints and limbs.",
    )
    parser.add_argument(
        "--max_poses",
        type=positive_int,
        default=8,
        help="Maximum number of pose detections to draw per frame.",
    )
    parser.add_argument("--hide_boxes", action="store_true", help="Draw skeletons without detection boxes.")
    return parser.parse_args()


def load_yolo(model_path):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is required for pose annotation. Install the project requirements "
            "or run: pip install ultralytics"
        ) from exc

    return YOLO(model_path)


def to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "cpu"):
        return value.cpu().numpy()
    return np.asarray(value)


def extract_pose_detections(result, max_poses):
    if result.keypoints is None:
        return []

    keypoints = to_numpy(result.keypoints.data)
    if keypoints is None or len(keypoints) == 0:
        return []

    boxes = to_numpy(result.boxes.xyxy) if result.boxes is not None else None
    scores = to_numpy(result.boxes.conf) if result.boxes is not None else None

    detections = []
    for idx, person_keypoints in enumerate(keypoints):
        score = float(scores[idx]) if scores is not None and idx < len(scores) else mean_keypoint_conf(person_keypoints)
        box = boxes[idx] if boxes is not None and idx < len(boxes) else None
        detections.append(
            {
                "box": box,
                "keypoints": person_keypoints,
                "score": score,
            }
        )

    detections.sort(key=lambda detection: detection["score"], reverse=True)
    return detections[:max_poses]


def mean_keypoint_conf(keypoints):
    if keypoints.shape[1] < 3:
        return 1.0
    valid = keypoints[:, 2] > 0
    if not np.any(valid):
        return 0.0
    return float(np.mean(keypoints[valid, 2]))


def keypoint_is_visible(keypoint, keypoint_conf):
    if len(keypoint) < 3:
        return True
    return keypoint[2] >= keypoint_conf


def draw_pose(frame, detection, keypoint_conf, hide_boxes=False):
    keypoints = detection["keypoints"]

    for limb_idx, (start_idx, end_idx) in enumerate(COCO_SKELETON):
        if start_idx >= len(keypoints) or end_idx >= len(keypoints):
            continue

        start = keypoints[start_idx]
        end = keypoints[end_idx]
        if not keypoint_is_visible(start, keypoint_conf) or not keypoint_is_visible(end, keypoint_conf):
            continue

        start_point = (int(round(start[0])), int(round(start[1])))
        end_point = (int(round(end[0])), int(round(end[1])))
        cv2.line(frame, start_point, end_point, LIMB_COLORS[limb_idx], 3, lineType=cv2.LINE_AA)

    for keypoint in keypoints:
        if keypoint_is_visible(keypoint, keypoint_conf):
            center = (int(round(keypoint[0])), int(round(keypoint[1])))
            cv2.circle(frame, center, 4, JOINT_COLOR, -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, center, 5, (20, 20, 20), 1, lineType=cv2.LINE_AA)

    if not hide_boxes and detection["box"] is not None:
        x1, y1, x2, y2 = detection["box"]
        cv2.rectangle(
            frame,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            BOX_COLOR,
            2,
            lineType=cv2.LINE_AA,
        )


def output_fourcc(path):
    suffix = Path(path).suffix.lower()
    if suffix in {".avi"}:
        return cv2.VideoWriter_fourcc(*"XVID")
    return cv2.VideoWriter_fourcc(*"mp4v")


def yolo_device_arg(device):
    if device == "auto":
        return None
    return device


def annotate_video(args):
    input_path = Path(args.path_input_video)
    output_path = Path(args.path_output_video)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise SystemExit(f"Input video metadata is invalid: {input_path}")

    writer = None
    progress = None

    try:
        model = load_yolo(args.path_pose_model)
        device = yolo_device_arg(args.device)

        writer = cv2.VideoWriter(
            str(output_path),
            output_fourcc(output_path),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise SystemExit(f"Could not create output video: {output_path}")

        if tqdm is not None and frame_count > 0:
            progress = tqdm(total=frame_count, desc="pose", unit="frame")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            predict_kwargs = {
                "imgsz": args.imgsz,
                "conf": args.conf,
                "iou": args.iou,
                "verbose": False,
            }
            if device is not None:
                predict_kwargs["device"] = device

            result = model.predict(frame, **predict_kwargs)[0]
            for detection in extract_pose_detections(result, args.max_poses):
                draw_pose(frame, detection, args.keypoint_conf, hide_boxes=args.hide_boxes)

            writer.write(frame)
            if progress is not None:
                progress.update(1)
    finally:
        if progress is not None:
            progress.close()
        cap.release()
        if writer is not None:
            writer.release()


def main():
    annotate_video(parse_args())


if __name__ == "__main__":
    main()
