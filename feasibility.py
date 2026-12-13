#!/usr/bin/env python3
"""Reproduce the analytical calculations in SUPPLEMENT.md."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE_DIAMETER_M = 0.04267
CAMERA_SETTINGS = [
    (640, 90), (640, 60), (1568, 90), (1920, 90), (1920, 60),
    (3840, 90), (3840, 60), (4608, 60), (3840, 30),
]


def ball_pixels(width, horizontal_fov_deg, distance_m, diameter_m=REFERENCE_DIAMETER_M):
    """Approximate central projection of an object with the specified diameter."""
    if min(width, distance_m, diameter_m) <= 0 or not 0 < horizontal_fov_deg < 180:
        raise ValueError("Invalid pinhole-camera parameters")
    return width * diameter_m / (2 * distance_m * math.tan(math.radians(horizontal_fov_deg / 2)))


def tiles(width, height, side=640, stride=512):
    """Number of square crops covering a frame with edge-aligned final tiles."""
    if min(width, height, side, stride) <= 0 or stride > side:
        raise ValueError("Tile dimensions and stride must permit continuous coverage")

    def count(length):
        return 1 + max(0, math.ceil((length - side) / stride))

    return count(width) * count(height)


def write_table(filename, rows):
    with (ROOT / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sampling_estimates(fps, delay_ms=90, deadline_ms=200):
    """Assume uniform onset phase, persistent visibility and constant processing time."""
    interval_ms = 1000 / fps
    return {
        "fps": fps,
        "mean_sample_wait_ms": round(interval_ms / 2, 3),
        "p95_sample_wait_ms": round(0.95 * interval_ms, 3),
        "assumed_constant_exposure_to_action_ms": delay_ms,
        "illustrative_p95_onset_ms": round(0.95 * interval_ms + delay_ms, 3),
        "deadline_ms": deadline_ms,
        "sampling_only_recall_ceiling": min(1.0, deadline_ms * fps / 1000),
    }


def main():
    write_table("sampling.csv", [sampling_estimates(rate) for rate in (3, 5, 10)])
    write_table("optics.csv", [
        {
            "image_width_px": width,
            "horizontal_fov_deg": fov,
            "distance_m": 10,
            "ball_diameter_px": round(ball_pixels(width, fov, 10), 4),
        }
        for width, fov in CAMERA_SETTINGS
    ])

    hfov = 2 * math.atan(math.tan(math.radians(75 / 2)) * 16 / math.hypot(16, 9))
    focal_px = 3840 / (2 * math.tan(math.radians(60 / 2)))
    summary = {
        "status": "Analytical estimates under the assumptions in SUPPLEMENT.md",
        "camera_75deg_diagonal_16_9_horizontal_deg": math.degrees(hfov),
        "camera_4608_ball_at_10m_px": ball_pixels(4608, math.degrees(hfov), 10),
        "4k_tiles_640_no_overlap": tiles(3840, 2160, 640, 640),
        "4k_tiles_640_stride512": tiles(3840, 2160),
        "4k_rgb_decimal_MB": 3840 * 2160 * 3 / 1e6,
        "4k_rgb_10fps_decimal_MB_per_s": 3840 * 2160 * 3 * 10 / 1e6,
        "smear_px_at_30deg_per_s_exposure_1_100s": focal_px * math.radians(30) * 0.01,
        "smear_px_at_30deg_per_s_exposure_1_1000s": focal_px * math.radians(30) * 0.001,
        "cascade_recall_conditional_example": 0.98 * 0.97 * 0.99,
        "poisson_95_upper_false_alerts_per_hour_zero_in_30min": -math.log(0.05) / 0.5,
        "zero_alert_hours_for_95_upper_rate_1_per_hour": -math.log(0.05),
    }
    output = json.dumps(summary, indent=2)
    (ROOT / "derived-estimates.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
