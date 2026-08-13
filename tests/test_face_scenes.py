from __future__ import annotations

from video_localizer.face_scenes import FaceSample, qualify_face_scene


def _sample(*, area: float = 0.16, eyes: bool = True) -> FaceSample:
    return FaceSample(
        face_count=1,
        largest_face_area_ratio=area,
        center_x=0.5,
        center_y=0.45,
        eyes_detected=eyes,
    )


def _qualify(samples: list[FaceSample], *, end: float = 4.0):
    return qualify_face_scene(
        index=1,
        start=0.0,
        end=end,
        samples=samples,
        minimum_scene_seconds=2.5,
        minimum_single_face_coverage=0.7,
        minimum_frontal_face_coverage=0.5,
        minimum_face_area_ratio=0.08,
        maximum_center_drift=0.3,
    )


def test_stable_large_frontal_face_is_syncable() -> None:
    scene = _qualify([_sample() for _ in range(7)])

    assert scene.syncable is True
    assert scene.reason == "stable_visible_face"


def test_small_face_is_not_sent_to_lip_sync() -> None:
    scene = _qualify([_sample(area=0.04) for _ in range(7)])

    assert scene.syncable is False
    assert scene.reason == "face_too_small"


def test_unstable_face_coverage_is_not_sent_to_lip_sync() -> None:
    samples = [_sample() for _ in range(4)] + [FaceSample(0, 0.0, None, None, False)] * 3
    scene = _qualify(samples)

    assert scene.syncable is False
    assert scene.reason == "no_stable_single_face"


def test_short_scene_is_not_sent_to_lip_sync() -> None:
    scene = _qualify([_sample() for _ in range(7)], end=2.0)

    assert scene.syncable is False
    assert scene.reason == "scene_too_short"
