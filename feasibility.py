#!/usr/bin/env python3
"""Reproduce analytical estimates in RESEARCH.md. No model benchmarks."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def ball_pixels(width, horizontal_fov_deg, distance_m, diameter_m=0.04267):
    if width <= 0 or not 0 < horizontal_fov_deg < 180 or distance_m <= 0:
        raise ValueError('Invalid pinhole-camera parameters')
    return width * diameter_m / (2 * distance_m * math.tan(math.radians(horizontal_fov_deg / 2)))

def tiles(width, height, side=640, stride=512):
    # Edge-aligned final tiles; use ceil to cover the whole image.
    def count(length):
        return 1 + max(0, math.ceil((length - side) / stride))
    return count(width) * count(height)

def main():
    rows = []
    for width, fov in [(640,90),(640,60),(1568,90),(1920,90),(1920,60),(3840,90),(3840,60),(4608,60),(3840,30)]:
        rows.append({'image_width_px':width,'horizontal_fov_deg':fov,'distance_m':10,'ball_diameter_px':round(ball_pixels(width,fov,10),4)})
    with (ROOT/'optics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    timing=[]
    for fps in (3,5,10):
        timing.append({'fps':fps,'mean_sample_wait_ms':round(500/fps,3),'p95_sample_wait_ms':round(950/fps,3),'assumed_constant_exposure_to_action_ms':90,'illustrative_p95_onset_ms':round(950/fps+90,3)})
    with (ROOT/'sampling.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=timing[0].keys());writer.writeheader();writer.writerows(timing)
    hfov=2*math.atan(math.tan(math.radians(75/2))*16/math.sqrt(16**2+9**2))
    focal_px=3840/(2*math.tan(math.radians(60/2)))
    summary={
      'status':'Analytical estimates, not inference measurements',
      'camera_75deg_diagonal_16_9_horizontal_deg':math.degrees(hfov),
      'camera_4608_ball_at_10m_px':ball_pixels(4608,math.degrees(hfov),10),
      '4k_tiles_640_no_overlap':tiles(3840,2160,640,640),
      '4k_tiles_640_stride512':tiles(3840,2160),
      '4k_rgb_decimal_MB':3840*2160*3/1e6,
      '4k_rgb_10fps_decimal_MB_per_s':3840*2160*3*10/1e6,
      'smear_px_at_30deg_per_s_exposure_1_100s':focal_px*math.radians(30)*.01,
      'smear_px_at_30deg_per_s_exposure_1_1000s':focal_px*math.radians(30)*.001,
      'cascade_recall_conditional_example':.98*.97*.99,
      'poisson_95_upper_false_alerts_per_hour_zero_in_30min':-math.log(.05)/.5,
      'zero_alert_hours_for_95_upper_rate_1_per_hour':-math.log(.05),
    }
    (ROOT/'derived-estimates.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
