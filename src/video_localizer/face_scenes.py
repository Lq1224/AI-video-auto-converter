from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from video_localizer.errors import MediaError
from video_localizer.media import _detect_scene_cuts, media_duration


@dataclass(frozen=True)
class FaceSample:
    face_count: int
    largest_face_area_ratio: float
    center_x: float | None
    center_y: float | None
    eyes_detected: bool


@dataclass(frozen=True)
class FaceScene:
    index: int
    start: float
    end: float
    duration: float
    syncable: bool
    reason: str
    samples: int
    single_face_coverage: float
    frontal_face_coverage: float
    median_face_area_ratio: float
    center_drift: float

    def as_dict(self) -> dict:
        return asdict(self)


def detect_face_scenes(
    video_path: Path,
    *,
    scene_threshold: float = 0.18,
    minimum_scene_seconds: float = 2.5,
    sample_count: int = 7,
    minimum_single_face_coverage: float = 0.7,
    minimum_frontal_face_coverage: float = 0.5,
    minimum_face_area_ratio: float = 0.08,
    maximum_center_drift: float = 0.3,
) -> list[FaceScene]:
    """Classify real video scenes for safe, selective lip synchronization."""
    if sample_count < 3:
        raise MediaError("Selective lip-sync requires at least three face samples per scene.")
    duration = media_duration(video_path)
    cuts = _detect_scene_cuts(video_path, threshold=scene_threshold)
    boundaries = _deduplicated_boundaries([0.0, *cuts, duration], duration=duration)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise MediaError(f"Could not open video for face-scene analysis: {video_path}")
    face_cascade = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    )
    eye_cascade = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_eye.xml")
    )
    if face_cascade.empty() or eye_cascade.empty():
        capture.release()
        raise MediaError("OpenCV face-detection models are unavailable.")

    scenes: list[FaceScene] = []
    try:
        for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]), start=1):
            scene_duration = end - start
            samples = [
                _sample_frame(
                    capture,
                    timestamp=start + scene_duration * (offset + 1) / (sample_count + 1),
                    face_cascade=face_cascade,
                    eye_cascade=eye_cascade,
                )
                for offset in range(sample_count)
            ]
            scenes.append(
                qualify_face_scene(
                    index=index,
                    start=start,
                    end=end,
                    samples=samples,
                    minimum_scene_seconds=minimum_scene_seconds,
                    minimum_single_face_coverage=minimum_single_face_coverage,
                    minimum_frontal_face_coverage=minimum_frontal_face_coverage,
                    minimum_face_area_ratio=minimum_face_area_ratio,
                    maximum_center_drift=maximum_center_drift,
                )
            )
    finally:
        capture.release()
    return scenes


def qualify_face_scene(
    *,
    index: int,
    start: float,
    end: float,
    samples: list[FaceSample],
    minimum_scene_seconds: float,
    minimum_single_face_coverage: float,
    minimum_frontal_face_coverage: float,
    minimum_face_area_ratio: float,
    maximum_center_drift: float,
) -> FaceScene:
    duration = max(0.0, end - start)
    count = len(samples)
    single_face = [sample for sample in samples if sample.face_count == 1]
    frontal = [sample for sample in single_face if sample.eyes_detected]
    single_coverage = len(single_face) / count if count else 0.0
    frontal_coverage = len(frontal) / count if count else 0.0
    face_areas = sorted(sample.largest_face_area_ratio for sample in single_face)
    median_area = face_areas[len(face_areas) // 2] if face_areas else 0.0
    centers = [
        (sample.center_x, sample.center_y)
        for sample in single_face
        if sample.center_x is not None and sample.center_y is not None
    ]
    center_drift = 0.0
    if centers:
        center_drift = max(
            max(value[axis] for value in centers) - min(value[axis] for value in centers)
            for axis in (0, 1)
        )

    if duration < minimum_scene_seconds:
        reason = "scene_too_short"
    elif single_coverage < minimum_single_face_coverage:
        reason = "no_stable_single_face"
    elif frontal_coverage < minimum_frontal_face_coverage:
        reason = "face_not_consistently_frontal"
    elif median_area < minimum_face_area_ratio:
        reason = "face_too_small"
    elif center_drift > maximum_center_drift:
        reason = "face_motion_too_large"
    else:
        reason = "stable_visible_face"

    return FaceScene(
        index=index,
        start=round(start, 6),
        end=round(end, 6),
        duration=round(duration, 6),
        syncable=reason == "stable_visible_face",
        reason=reason,
        samples=count,
        single_face_coverage=round(single_coverage, 3),
        frontal_face_coverage=round(frontal_coverage, 3),
        median_face_area_ratio=round(median_area, 4),
        center_drift=round(center_drift, 4),
    )


def _sample_frame(
    capture,
    *,
    timestamp: float,
    face_cascade,
    eye_cascade,
) -> FaceSample:
    capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp) * 1000.0)
    ok, frame = capture.read()
    if not ok or frame is None:
        return FaceSample(0, 0.0, None, None, False)
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    minimum_width = max(32, round(width * 0.06))
    minimum_height = max(32, round(height * 0.035))
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(minimum_width, minimum_height),
    )
    if len(faces) == 0:
        return FaceSample(0, 0.0, None, None, False)
    x, y, face_width, face_height = max(
        faces,
        key=lambda value: int(value[2]) * int(value[3]),
    )
    upper_face = gray[y : y + round(face_height * 0.65), x : x + face_width]
    eyes = eye_cascade.detectMultiScale(
        upper_face,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(max(12, round(face_width * 0.12)),) * 2,
    )
    return FaceSample(
        face_count=len(faces),
        largest_face_area_ratio=(face_width * face_height) / (width * height),
        center_x=(x + face_width / 2) / width,
        center_y=(y + face_height / 2) / height,
        eyes_detected=len(eyes) >= 1,
    )


def _deduplicated_boundaries(values: list[float], *, duration: float) -> list[float]:
    result: list[float] = []
    for value in sorted(max(0.0, min(duration, float(item))) for item in values):
        if not result or value - result[-1] >= 0.08:
            result.append(value)
    if not result or result[0] > 0:
        result.insert(0, 0.0)
    if duration - result[-1] >= 0.001:
        result.append(duration)
    else:
        result[-1] = duration
    return result
