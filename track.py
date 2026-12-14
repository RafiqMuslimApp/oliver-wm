#!/usr/bin/env python3
"""Track a moving watermark with template matching and inpaint it per frame.

Modes:
  track  - a template from --templates matched the clip; follow it and inpaint each frame
  static - no template matched; inpaint the fixed box at --corner (same box delogo used)
Prints one JSON line with the outcome.
"""
import argparse, glob, json, os, subprocess, sys, time
import cv2
import numpy as np


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                          '-show_entries', 'stream=width,height,r_frame_rate,nb_frames',
                          '-of', 'json', path], capture_output=True, text=True).stdout
    s = json.loads(out)['streams'][0]
    num, den = s['r_frame_rate'].split('/')
    return int(s['width']), int(s['height']), float(num) / float(den)


def open_writer(dst, src, W, H, fps, crf, preset):
    cmd = ['ffmpeg', '-y', '-v', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H), '-r', str(fps), '-i', '-',
           '-i', src,
           '-map', '0:v', '-map', '1:a?', '-c:v', 'libx264', '-crf', str(crf), '-preset', preset,
           '-pix_fmt', 'yuv420p', '-c:a', 'copy', '-shortest', '-movflags', '+faststart', dst]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def corner_box(corner, W, H):
    bw, bh, m = int(W * 0.32), int(H * 0.16), int(W * 0.01)
    if corner == 'bl':
        return m, H - bh - m, bw, bh
    if corner == 'tr':
        return W - bw - m, m, bw, bh
    if corner == 'tl':
        return m, m, bw, bh
    return W - bw - m, H - bh - m, bw, bh


def best_template(templates, frames):
    best = None
    for path in sorted(glob.glob(os.path.join(templates, '*.png'))):
        tpl0 = cv2.imread(path)
        if tpl0 is None:
            continue
        for scale in [round(0.25 + 0.05 * i, 2) for i in range(36)]:
            tpl = cv2.resize(tpl0, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            th, tw = tpl.shape[:2]
            if th < 8 or tw < 8:
                continue
            hits, score, pos = 0, 0.0, None
            for f in frames:
                if f.shape[0] < th or f.shape[1] < tw:
                    continue
                r = cv2.matchTemplate(f, tpl, cv2.TM_CCOEFF_NORMED)
                _, mx, _, ml = cv2.minMaxLoc(r)
                if mx > 0.55:
                    hits += 1
                    if mx > score:
                        score, pos = mx, ml
            if hits >= 2 and (best is None or score > best[0]):
                best = (score, tpl, pos, path, scale)
    return best


def detect_static_overlay(frames, W, H):
    """Find a persistent high-frequency overlay (platform logo/text) in edge bands."""
    small = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        small.append(cv2.resize(g, (480, int(H * 480 / W)), interpolation=cv2.INTER_AREA))
    sh, sw = small[0].shape
    D = []
    for g in small:
        blur = cv2.medianBlur(g, 15)
        D.append(g.astype(np.float32) - blur.astype(np.float32))
    D = np.stack(D)
    med = np.median(D, axis=0)
    consistency = (np.abs(D - med[None]).mean(axis=0))
    m = ((np.abs(med) > 12) & (consistency < 8)).astype(np.uint8)
    # watermarks sit in a corner: only look inside the four corner boxes
    bw, bh = int(sw * 0.34), int(sh * 0.20)
    band = np.zeros((sh, sw), np.uint8)
    band[sh - bh:, sw - bw:] = 1
    band[sh - bh:, :bw] = 1
    band[:bh, sw - bw:] = 1
    band[:bh, :bw] = 1
    m = m & band
    m = cv2.dilate(m, np.ones((9, 9), np.uint8), iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    best = None
    min_w = max(8, int(sw * 0.045))
    min_h = max(6, int(sh * 0.022))
    for i in range(1, n):
        area = int(st[i, 4])
        if area < 20 or area > 0.08 * sw * sh:
            continue
        x, y, w, h = int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])
        if w < min_w or h < min_h or w > sw * 0.6:
            continue
        density = area / float(w * h)
        if density < 0.08:
            continue
        score = area * density
        if best is None or score > best[0]:
            best = (score, x, y, w, h)
    if not best:
        return None
    _, x, y, w, h = best
    k = W / 480.0
    pad = 4
    return (max(0, int(x * k) - pad), max(0, int(y * k) - pad),
            min(W, int((x + w) * k) + pad), min(H, int((y + h) * k) + pad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--templates', default='templates')
    ap.add_argument('--corner', default='br')
    ap.add_argument('--crf', default='18')
    ap.add_argument('--preset', default='veryfast')
    a = ap.parse_args()

    W, H, fps = probe(a.src)
    cap = cv2.VideoCapture(a.src)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    samples = []
    for frac in (0.15, 0.5, 0.85):
        idx = max(0, min(total - 1, int(total * frac)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if ok:
            samples.append(f)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    pick = best_template(a.templates, samples) if samples else None
    enc = open_writer(a.dst, a.src, W, H, fps, a.crf, a.preset)

    t0 = time.time()
    n = 0
    if pick:
        score0, tpl, pos, path, scale = pick
        th, tw = tpl.shape[:2]
        last = list(pos)
        hits = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            sx, sy = max(0, last[0] - 90), max(0, last[1] - 60)
            ex, ey = min(W, last[0] + tw + 90), min(H, last[1] + th + 60)
            roi = frame[sy:ey, sx:ex]
            found = False
            if roi.shape[0] >= th and roi.shape[1] >= tw:
                r = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
                _, mx, _, ml = cv2.minMaxLoc(r)
                if mx > 0.35:
                    last = [sx + ml[0], sy + ml[1]]
                    found = True
            if not found:
                r = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
                _, mx, _, ml = cv2.minMaxLoc(r)
                if mx > 0.45:
                    last = [ml[0], ml[1]]
                    found = True
            if found:
                hits += 1
                pad = max(4, tw // 25)
                x0, y0 = max(0, last[0] - pad), max(0, last[1] - pad)
                x1, y1 = min(W, last[0] + tw + pad), min(H, last[1] + th + pad)
                m = 12
                rx0, ry0 = max(0, x0 - m), max(0, y0 - m)
                rx1, ry1 = min(W, x1 + m), min(H, y1 + m)
                patch = frame[ry0:ry1, rx0:rx1]
                mask = np.zeros(patch.shape[:2], np.uint8)
                mask[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = 255
                frame[ry0:ry1, rx0:rx1] = cv2.inpaint(patch, mask, 4, cv2.INPAINT_TELEA)
            enc.stdin.write(frame.tobytes())
            n += 1
        mode = 'track'
        meta = {'template': os.path.basename(path), 'scale': scale, 'sample_score': round(float(score0), 3),
                'frames_with_mark': hits}
    else:
        box = detect_static_overlay(samples, W, H) if samples else None
        if box:
            x0, y0, x1, y1 = box
        else:
            x0, y0, bw, bh = corner_box(a.corner, W, H)
            x1, y1 = x0 + bw, y0 + bh
        mask_full = np.zeros((H, W), np.uint8)
        mask_full[y0:y1, x0:x1] = 255
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.inpaint(frame, mask_full, 5, cv2.INPAINT_TELEA)
            enc.stdin.write(frame.tobytes())
            n += 1
        mode = 'auto-static' if box else 'static'
        meta = {'box': [x0, y0, x1 - x0, y1 - y0]} if box else {'corner': a.corner, 'box': [x0, y0, x1 - x0, y1 - y0]}
    enc.stdin.close()
    rc = enc.wait()
    cap.release()
    if rc != 0:
        raise SystemExit('ffmpeg encode failed rc=%d' % rc)
    meta.update({'mode': mode, 'frames': n, 'seconds': round(time.time() - t0, 1),
                 'ms_per_frame': round((time.time() - t0) / max(1, n) * 1000, 1)})
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
