import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
from typing import List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from PIL import Image, ImageOps

app = FastAPI(title="Softtech Media Helper")
HELPER_KEY = os.environ.get("HELPER_KEY", "").strip()


def check_auth(x_helper_key: Optional[str]):
    if HELPER_KEY and (not x_helper_key or x_helper_key.strip() != HELPER_KEY):
        raise HTTPException(status_code=401, detail="Unauthorized")


def trim_sticker_rgba(raw_bytes: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 15)
    if len(xs) > 0 and len(ys) > 0:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        im = im.crop((x0, y0, x1, y1))
    return im


def detect_sticker_on_bgr(frame_bgr: np.ndarray, sticker_rgba: Image.Image) -> Tuple[bool, float]:
    """Multi-scale template match (alpha-aware grayscale + RGB color verification)."""
    fh, fw = frame_bgr.shape[:2]
    if fh < 32 or fw < 32:
        return False, 0.0
    # Work on a normalized frame (max side 720px) for speed & consistency
    scale_f = 1.0
    max_side = max(fh, fw)
    if max_side > 720:
        scale_f = 720.0 / max_side
        frame_bgr = cv2.resize(frame_bgr, (max(1, int(fw * scale_f)), max(1, int(fh * scale_f))), interpolation=cv2.INTER_AREA)
        fh, fw = frame_bgr.shape[:2]

    frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    sw0, sh0 = sticker_rgba.size
    if sw0 < 8 or sh0 < 8:
        return False, 0.0
    aspect = sh0 / float(sw0)

    best_score = 0.0
    best_color = 0.0
    # Test scales from 6% to 44% of frame width
    fracs = [0.07, 0.09, 0.11, 0.13, 0.15, 0.17, 0.19, 0.21, 0.24, 0.28, 0.33, 0.39]
    for frac in fracs:
        tw = int(round(fw * frac))
        th = int(round(tw * aspect))
        if tw < 18 or th < 18 or tw >= fw - 2 or th >= fh - 2:
            continue
        stk_r = sticker_rgba.resize((tw, th), Image.LANCZOS)
        stk_np = np.array(stk_r)  # RGBA
        alpha = stk_np[:, :, 3]
        mask = (alpha > 30).astype(np.uint8) * 255
        opaque_ratio = float(np.count_nonzero(mask)) / float(tw * th)
        if opaque_ratio < 0.08:
            continue
        stk_bgr = cv2.cvtColor(stk_np[:, :, :3], cv2.COLOR_RGB2BGR)
        stk_gray = cv2.cvtColor(stk_bgr, cv2.COLOR_BGR2GRAY)

        try:
            if opaque_ratio < 0.92:
                res = cv2.matchTemplate(frame_gray, stk_gray, cv2.TM_CCOEFF_NORMED, mask=mask)
            else:
                res = cv2.matchTemplate(frame_gray, stk_gray, cv2.TM_CCOEFF_NORMED)
        except Exception:
            res = cv2.matchTemplate(frame_gray, stk_gray, cv2.TM_CCOEFF_NORMED)

        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            # Verify RGB color correlation on the matched patch
            x, y = max_loc
            patch = frame_bgr[y:y + th, x:x + tw]
            if patch.shape[:2] == (th, tw):
                m_bool = alpha > 30
                p_vec = patch[m_bool].astype(np.float32).reshape(-1)
                s_vec = stk_bgr[m_bool].astype(np.float32).reshape(-1)
                if p_vec.size > 24:
                    p_std = float(np.std(p_vec))
                    s_std = float(np.std(s_vec))
                    if p_std > 2.0 and s_std > 2.0:
                        corr = float(np.corrcoef(p_vec, s_vec)[0, 1])
                        if np.isnan(corr):
                            corr = 0.0
                    else:
                        corr = 0.0
                else:
                    corr = 0.0
                if corr >= 0.52:
                    best_score = float(max_val)
                    best_color = corr
                    if best_score >= 0.84 and best_color >= 0.72:
                        break

    matched = best_score >= 0.62 and best_color >= 0.55
    return matched, round(best_score, 3)


def make_jpeg_b64(img_rgb: Image.Image, max_side: int = 512, quality: int = 76) -> str:
    im = img_rgb.copy()
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def ffprobe_video(path: str) -> Tuple[int, int, float]:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height:stream_tags=rotate:format=duration",
        "-of", "json", path,
    ]
    out = subprocess.check_output(cmd, timeout=20).decode("utf-8", errors="ignore")
    data = json.loads(out)
    streams = data.get("streams") or [{}]
    st = streams[0]
    w = int(st.get("width") or 0)
    h = int(st.get("height") or 0)
    rot = int((st.get("tags") or {}).get("rotate") or 0)
    if abs(rot) in (90, 270):
        w, h = h, w
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    return w, h, dur


def extract_video_frames(path: str, duration: float, max_frames: int = 8) -> List[np.ndarray]:
    if duration <= 0.1:
        times = [0.0]
    else:
        n = min(max_frames, max(3, int(round(duration / 2.5)) + 1))
        if n == 1:
            times = [duration * 0.5]
        else:
            start = min(0.3, duration * 0.05)
            end = max(start, duration - min(0.4, duration * 0.08))
            times = [start + (end - start) * i / (n - 1) for i in range(n)]

    frames = []
    tmpdir = os.path.dirname(path)
    for idx, t in enumerate(times):
        fp = os.path.join(tmpdir, f"f_{idx}.jpg")
        cmd = [
            "ffmpeg", "-y", "-ss", f"{t:.2f}", "-i", path,
            "-frames:v", "1", "-vf", "scale='min(720,iw)':'min(720,ih)':force_original_aspect_ratio=decrease",
            "-q:v", "4", fp,
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=True)
            if os.path.exists(fp):
                bgr = cv2.imread(fp)
                if bgr is not None:
                    frames.append(bgr)
        except Exception:
            pass
    return frames


def compute_sticker_box(media_w: int, media_h: int, stk_w: int, stk_h: int, pos: str, scale: float) -> Tuple[int, int, int, int]:
    scale = max(0.08, min(0.35, float(scale)))
    tw = max(44, int(round(media_w * scale)))
    th = max(24, int(round(tw * (stk_h / float(max(1, stk_w))))))
    max_h = max(44, int(round(media_h * 0.34)))
    if th > max_h:
        th = max_h
        tw = max(24, int(round(th * (stk_w / float(max(1, stk_h))))))
    margin = max(10, int(round(min(media_w, media_h) * 0.025)))
    pos = (pos or "bm").lower()
    if pos == "tl":
        x, y = margin, margin
    elif pos == "tr":
        x, y = max(0, media_w - tw - margin), margin
    elif pos == "bl":
        x, y = margin, max(0, media_h - th - margin)
    elif pos == "br":
        x, y = max(0, media_w - tw - margin), max(0, media_h - th - margin)
    else:  # 'bm' bottom middle (default)
        x, y = max(0, (media_w - tw) // 2), max(0, media_h - th - margin)
    return x, y, tw, th


@app.get("/health")
def health():
    return {"ok": True, "ffmpeg": shutil.which("ffmpeg") is not None, "cv2": cv2.__version__}


@app.post("/inspect")
async def inspect_media(
    media: UploadFile = File(...),
    kind: str = Form("image"),
    sticker: Optional[UploadFile] = File(None),
    check_women: str = Form("1"),
    check_sticker: str = Form("1"),
    x_helper_key: Optional[str] = Header(None),
):
    check_auth(x_helper_key)
    raw = await media.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty media")

    stk_img = None
    if sticker is not None and check_sticker == "1":
        stk_bytes = await sticker.read()
        if stk_bytes:
            stk_img = trim_sticker_rgba(stk_bytes)

    if kind == "image":
        pil_im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        w, h = pil_im.size
        bgr = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
        has_stk, score = (False, 0.0)
        if stk_img is not None:
            has_stk, score = detect_sticker_on_bgr(bgr, stk_img)
        frames_b64 = [make_jpeg_b64(pil_im, 512, 74)] if check_women == "1" else []
        return {
            "ok": True,
            "kind": "image",
            "width": w,
            "height": h,
            "duration": 0.0,
            "has_sticker": has_stk,
            "sticker_score": score,
            "frames": frames_b64,
        }

    # Video path
    tmpdir = tempfile.mkdtemp(prefix="st_ins_")
    try:
        vpath = os.path.join(tmpdir, "in.mp4")
        with open(vpath, "wb") as f:
            f.write(raw)
        w, h, dur = ffprobe_video(vpath)
        bgr_frames = extract_video_frames(vpath, dur, max_frames=8)
        if not bgr_frames:
            raise HTTPException(status_code=422, detail="Could not decode video frames")

        has_stk = False
        best_score = 0.0
        if stk_img is not None:
            # Sample up to 3 representative frames (start, mid, end)
            idxs = sorted(set([0, len(bgr_frames) // 2, len(bgr_frames) - 1]))
            hits = 0
            for i in idxs:
                m, sc = detect_sticker_on_bgr(bgr_frames[i], stk_img)
                if sc > best_score:
                    best_score = sc
                if m:
                    hits += 1
            has_stk = (hits >= 2) or (hits >= 1 and best_score >= 0.72) or (len(idxs) == 1 and hits == 1)

        frames_b64 = []
        if check_women == "1":
            for bgr in bgr_frames:
                rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                frames_b64.append(make_jpeg_b64(rgb, 448, 72))

        return {
            "ok": True,
            "kind": "video",
            "width": w,
            "height": h,
            "duration": round(dur, 2),
            "has_sticker": has_stk,
            "sticker_score": round(best_score, 3),
            "frames": frames_b64,
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@app.post("/stamp")
async def stamp_media(
    media: UploadFile = File(...),
    kind: str = Form("image"),
    sticker: UploadFile = File(...),
    pos: str = Form("bm"),
    scale: float = Form(0.18),
    x_helper_key: Optional[str] = Header(None),
):
    check_auth(x_helper_key)
    raw = await media.read()
    stk_raw = await sticker.read()
    if not raw or not stk_raw:
        raise HTTPException(status_code=400, detail="Missing media or sticker")

    stk_rgba = trim_sticker_rgba(stk_raw)

    if kind == "image":
        pil_im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGBA")
        w, h = pil_im.size
        x, y, tw, th = compute_sticker_box(w, h, stk_rgba.size[0], stk_rgba.size[1], pos, scale)
        stk_resized = stk_rgba.resize((tw, th), Image.LANCZOS)
        pil_im.alpha_composite(stk_resized, (x, y))
        out_rgb = pil_im.convert("RGB")
        buf = io.BytesIO()
        out_rgb.save(buf, format="JPEG", quality=86, optimize=True)
        thumb_b64 = make_jpeg_b64(out_rgb, 160, 68)
        return {
            "ok": True,
            "kind": "image",
            "mimetype": "image/jpeg",
            "width": w,
            "height": h,
            "seconds": 0,
            "thumb_b64": thumb_b64,
            "media_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }

    # Video stamp via FFmpeg
    tmpdir = tempfile.mkdtemp(prefix="st_smp_")
    try:
        in_path = os.path.join(tmpdir, "in.mp4")
        stk_path = os.path.join(tmpdir, "stk.png")
        out_path = os.path.join(tmpdir, "out.mp4")
        thumb_path = os.path.join(tmpdir, "thumb.jpg")
        with open(in_path, "wb") as f:
            f.write(raw)

        w, h, dur = ffprobe_video(in_path)
        if w <= 0 or h <= 0:
            raise HTTPException(status_code=422, detail="Invalid video dimensions")

        x, y, tw, th = compute_sticker_box(w, h, stk_rgba.size[0], stk_rgba.size[1], pos, scale)
        stk_rgba.resize((tw, th), Image.LANCZOS).save(stk_path, format="PNG")

        # Try copying audio first (fast), fall back to AAC re-encode if needed
        base_cmd = [
            "ffmpeg", "-y", "-i", in_path, "-i", stk_path,
            "-filter_complex", f"[0:v][1:v]overlay={x}:{y}:format=auto,scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1", "-crf", "25", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ]
        r = subprocess.run(base_cmd + ["-c:a", "copy", out_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        if r.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) < 1000:
            r2 = subprocess.run(base_cmd + ["-c:a", "aac", "-b:a", "128k", out_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            if r2.returncode != 0 or not os.path.exists(out_path):
                raise HTTPException(status_code=500, detail="ffmpeg stamp failed: " + r2.stderr.decode(errors="ignore")[-250:])

        # Grab thumbnail from stamped video
        subprocess.run(
            ["ffmpeg", "-y", "-ss", "0.1", "-i", out_path, "-frames:v", "1",
             "-vf", "scale='min(160,iw)':'min(160,ih)':force_original_aspect_ratio=decrease", "-q:v", "6", thumb_path],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
        )
        thumb_b64 = ""
        if os.path.exists(thumb_path):
            with open(thumb_path, "rb") as tf:
                thumb_b64 = base64.b64encode(tf.read()).decode("ascii")

        with open(out_path, "rb") as of:
            out_bytes = of.read()

        ow, oh, odur = ffprobe_video(out_path)
        return {
            "ok": True,
            "kind": "video",
            "mimetype": "video/mp4",
            "width": ow or w,
            "height": oh or h,
            "seconds": max(1, int(round(odur or dur))),
            "thumb_b64": thumb_b64,
            "media_b64": base64.b64encode(out_bytes).decode("ascii"),
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
