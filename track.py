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



# per-app default watermark geometry: (corner, width fraction, height fraction)
APP_BOX = {
    'tiktok': ('br', 0.26, 0.16),      # logo + "TikTok" + @username, measured on a real export
    'capcut': ('br', 0.20, 0.09),      # 18% x 7% per public dataset + padding
    'instagram': ('bl', 0.34, 0.10),   # instagram.com/username line
    'snapchat': ('bl', 0.32, 0.11),    # ghost logo + username
    'inshot': ('br', 0.18, 0.08),      # small InShot badge
}

def app_box(name, W, H):
    corner, fw, fh = APP_BOX.get(name, ('br', 0.26, 0.16))
    bw, bh = int(W * fw), int(H * fh)
    m = max(2, int(W * 0.008))
    if corner == 'br':
        return (W - bw - m, H - bh - m, W - m, H - m)
    if corner == 'bl':
        return (m, H - bh - m, bw + m, H - m)
    if corner == 'tr':
        return (W - bw - m, m, W - m, bh + m)
    return (m, m, bw + m, bh + m)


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
    """Propose overlay boxes anywhere in the frame (any app, any size).

    Uses the peak high-frequency response across sampled frames so a mark that
    fades in and out is still caught, then filters by size/aspect/density and
    rejects subtitle-like bands. Returns full-resolution (x0, y0, x1, y1) boxes.
    """
    small = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        small.append(cv2.resize(g, (480, int(H * 480 / W)), interpolation=cv2.INTER_AREA))
    sh, sw = small[0].shape
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    # white top-hat isolates small bright overlays (logos, wordmarks) from backgrounds
    peak = np.stack([cv2.morphologyEx(g, cv2.MORPH_TOPHAT, kern) for g in small]).max(axis=0)
    m = (peak > 35).astype(np.uint8)
    m = cv2.dilate(m, np.ones((9, 9), np.uint8), iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    k = W / 480.0
    cands = []
    for i in range(1, n):
        area = int(st[i, 4])
        x, y, w, h = int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])
        if area < 40:
            continue
        if w > sw * 0.55 or h > sh * 0.30:
            continue
        if w < max(10, int(sw * 0.05)) or h < max(6, int(sh * 0.02)):
            continue
        density = area / float(w * h)
        if density < 0.10:
            continue
        cx, cy = x + w / 2.0, y + h / 2.0
        # subtitle band: wide, centred horizontally, lower-middle of the frame
        if w > sw * 0.28 and abs(cx - sw / 2.0) < sw * 0.22 and sh * 0.45 < cy < sh * 0.92:
            continue
        edge = min(x, y, sw - (x + w), sh - (y + h)) / float(min(sw, sh))
        edge_w = 1.0 + 2.0 * max(0.0, 1.0 - edge * 4.0)
        cands.append((area * density * edge_w, x, y, w, h))
    cands.sort(reverse=True)
    boxes = []
    for _, x, y, w, h in cands[:4]:
        pad = 4
        bx0, by0 = max(0, int(x * k) - pad), max(0, int(y * k) - pad)
        bx1, by1 = min(W, int((x + w) * k) + pad), min(H, int((y + h) * k) + pad)
        if any(not (bx1 < a or bx0 > c or by1 < b or by0 > d) for (a, b, c, d) in boxes):
            continue
        boxes.append((bx0, by0, bx1, by1))
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--templates', default='templates')
    ap.add_argument('--corner', default='br')
    ap.add_argument('--app', default='')
    ap.add_argument('--crf', default='18')
    ap.add_argument('--preset', default='veryfast')
    a = ap.parse_args()

    W, H, fps = probe(a.src)
    cap = cv2.VideoCapture(a.src)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    samples = []
    for frac in (0.08, 0.2, 0.32, 0.44, 0.56, 0.68, 0.8, 0.92):
        idx = max(0, min(total - 1, int(total * frac)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if ok:
            samples.append(f)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    pick = None if a.app else (best_template(a.templates, samples) if samples else None)
    enc = open_writer(a.dst, a.src, W, H, fps, a.crf, a.preset)

    t0 = time.time()
    n = 0
    extra_boxes = [app_box(a.app, W, H)] if a.app else (detect_static_overlay(samples, W, H) if samples else [])
    static_mask = np.zeros((H, W), np.uint8)
    for (a0, b0, a1, b1) in extra_boxes:
        static_mask[b0:b1, a0:a1] = 255
    if static_mask.any():
        ys, xs = np.where(static_mask > 0)
        sx0, sy0, sx1, sy1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    else:
        sx0 = sy0 = sx1 = sy1 = 0
    static_sub = static_mask[sy0:sy1, sx0:sx1] if static_mask.any() else None
    if pick:
        score0, tpl, pos, path, scale = pick
        th, tw = tpl.shape[:2]
        last = list(pos)
        hits = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if static_sub is not None:
                patch = frame[sy0:sy1, sx0:sx1]
                frame[sy0:sy1, sx0:sx1] = cv2.inpaint(patch, static_sub, 4, cv2.INPAINT_TELEA)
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
                'frames_with_mark': hits, 'static_boxes': [list(b) for b in extra_boxes]}
    else:
        boxes = extra_boxes
        detected = bool(boxes)
        if not boxes:
            x0, y0, bw, bh = corner_box(a.corner, W, H)
            boxes = [(x0, y0, x0 + bw, y0 + bh)]
        mask_full = np.zeros((H, W), np.uint8)
        for (x0, y0, x1, y1) in boxes:
            mask_full[y0:y1, x0:x1] = 255
        ys, xs = np.where(mask_full > 0)
        ux0, uy0, ux1, uy1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        sub = mask_full[uy0:uy1, ux0:ux1]
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            region = frame[uy0:uy1, ux0:ux1]
            frame[uy0:uy1, ux0:ux1] = cv2.inpaint(region, sub, 5, cv2.INPAINT_TELEA)
            enc.stdin.write(frame.tobytes())
            n += 1
        mode = ('app:' + a.app) if a.app else ('auto-static' if detected else 'static')
        meta = {'boxes': [list(b) for b in boxes]}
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
