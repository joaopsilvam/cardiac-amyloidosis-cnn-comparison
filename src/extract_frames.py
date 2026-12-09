"""Extract 25 frames per TTE video and apply the fixed ultrasound-sector mask.

Expected input layout:   <videos_dir>/<class>/<video>.avi   with class in {amiloidose, nao_amiloidose}
Output layout:           <out_dir>/<class>/<video>_frame_XX.jpg

Usage:  python src/extract_frames.py --videos_dir VIDEOS --out_dir frames_extraidos
"""
import argparse
import os

import cv2
import numpy as np

CLASSES = ['amiloidose', 'nao_amiloidose']
VIDEO_EXT = ('.avi', '.mp4', '.mov', '.mkv')


def sector_mask(img, radius_fraction=0.85, angle_range=(30, 150)):
    """Keep only the circular sector with apex at the top center of the image."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    radius = int(min(h, w) * radius_fraction)
    cv2.ellipse(mask, center=(w // 2, 0), axes=(radius, radius), angle=0,
                startAngle=angle_range[0], endAngle=angle_range[1], color=255, thickness=-1)
    return cv2.bitwise_and(img, img, mask=mask)


def extract_frames(video_path, num_frames=25):
    """Frames sampled at a fixed step (total_frames // num_frames); the last frame is
    repeated when the video has fewer than num_frames frames."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0 or not cap.isOpened():
        raise IOError(f'cannot open {video_path}')
    step = max(total // num_frames, 1)
    frames = []
    while len(frames) < num_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, len(frames) * step)
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    while frames and len(frames) < num_frames:
        frames.append(frames[-1])
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--videos_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--num_frames', type=int, default=25)
    args = ap.parse_args()
    for cls in CLASSES:
        src = os.path.join(args.videos_dir, cls)
        dst = os.path.join(args.out_dir, cls)
        os.makedirs(dst, exist_ok=True)
        for fname in sorted(os.listdir(src)):
            if not fname.lower().endswith(VIDEO_EXT):
                continue
            name = os.path.splitext(fname)[0]
            for i, frame in enumerate(extract_frames(os.path.join(src, fname), args.num_frames)):
                cv2.imwrite(os.path.join(dst, f'{name}_frame_{i:02d}.jpg'), sector_mask(frame))
            print(f'{cls}/{name}: done')


if __name__ == '__main__':
    main()
