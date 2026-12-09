import base64
import hashlib
import hmac
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import requests
from cryptography.hazmat.primitives import hashes, padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from PIL import Image, ImageDraw, ImageOps

GUARD_BASE = os.environ.get("GUARD_BASE", "https://softtech-linkguard.softtech-undercut.workers.dev").rstrip("/")
JOB_ID = os.environ["JOB_ID"].strip()
JOB_TOKEN = os.environ["JOB_TOKEN"].strip()


def decrypt_wa_media(enc_bytes: bytes, media_key_b64: str, kind: str) -> bytes:
    media_key = base64.b64decode(media_key_b64)
    info = b"WhatsApp Video Keys" if kind == "video" else b"WhatsApp Image Keys"
    expanded = HKDF(algorithm=hashes.SHA256(), length=112, salt=b"", info=info).derive(media_key)
    iv, cipher_key, mac_key = expanded[:16], expanded[16:48], expanded[48:80]
    body, mac = enc_bytes[:-10], enc_bytes[-10:]
    sig = hmac.new(mac_key, iv + body, hashlib.sha256).digest()[:10]
    if not hmac.compare_digest(sig, mac):
        raise ValueError("WhatsApp media MAC mismatch")
    dec = Cipher(algorithms.AES(cipher_key), modes.CBC(iv)).decryptor()
    padded = dec.update(body) + dec.finalize()
    unpadder = padding.PKCS7(128).unpadder()
    return unpadder.update(padded) + unpadder.finalize()


def data_url_to_bytes(du: str) -> bytes:
    if not du:
        return b""
    if "," in du:
        du = du.split(",", 1)[1]
    return base64.b64decode(du)


def trim_sticker_rgba(raw_bytes: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    arr = np.array(im)
    ys, xs = np.where(arr[:, :, 3] > 15)
    if len(xs) > 0 and len(ys) > 0:
        im = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return im


def _edge_mag(ch: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def detect_sticker_on_bgr(frame_bgr: np.ndarray, sticker_rgba: Image.Image):
    fh, fw = frame_bgr.shape[:2]
    if fh < 32 or fw < 32:
        return False, 0.0
    bbox = sticker_rgba.getbbox()
    if bbox:
        sticker_rgba = sticker_rgba.crop(bbox)
    sw0, sh0 = sticker_rgba.size
    if sw0 < 8 or sh0 < 8:
        return False, 0.0

    max_side = max(fh, fw)
    if max_side > 800:
        sf = 800.0 / max_side
        frame_bgr = cv2.resize(frame_bgr, (max(1, int(fw * sf)), max(1, int(fh * sf))), interpolation=cv2.INTER_AREA)
        fh, fw = frame_bgr.shape[:2]

    # Chromatic-aware edge map: detects opaque AND semi-transparent (e.g. 50% opacity) stickers on any background!
    f_edge = np.maximum.reduce([_edge_mag(frame_bgr[:, :, c]) for c in range(3)])
    f_edge = np.log1p(f_edge).astype(np.float32)

    s_full = np.array(sticker_rgba)
    s_a = s_full[:, :, 3]
    a_max = max(1, int(s_a.max()))
    s_mb = s_a > max(16, int(a_max * 0.25))
    stk_rgb_mean = s_full[:, :, :3][s_mb].mean(axis=0) if np.count_nonzero(s_mb) > 10 else np.array([128.0, 128.0, 128.0])
    stk_tint = stk_rgb_mean - stk_rgb_mean.mean()
    tint_norm = float(np.linalg.norm(stk_tint))

    def _scan(stk_im: Image.Image, fracs):
        sw, sh = stk_im.size
        asp = sh / float(max(1, sw))
        b_score, b_tcos = 0.0, 0.0
        for frac in fracs:
            tw = int(round(fw * frac))
            th = int(round(tw * asp))
            if tw < 22 or th < 12 or tw >= fw - 4 or th >= fh - 4:
                continue
            pad = 2
            canv = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
            canv.paste(stk_im.resize((tw, th), Image.LANCZOS), (pad, pad))
            sn = np.array(canv)
            sa = sn[:, :, 3]
            sa_max = max(1.0, float(sa.max()))
            t_edge_a = _edge_mag(sa)
            s_gray = cv2.cvtColor(sn[:, :, :3], cv2.COLOR_RGB2GRAY)
            t_edge_g = _edge_mag(s_gray) * (sa.astype(np.float32) / sa_max)
            t_edge = np.log1p(np.maximum(t_edge_a, t_edge_g * 0.7)).astype(np.float32)

            res = cv2.matchTemplate(f_edge, t_edge, cv2.TM_CCOEFF_NORMED)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            for _ in range(8):
                _, mx, _, loc = cv2.minMaxLoc(res)
                if mx <= b_score or mx < 0.34:
                    break
                x, y = loc
                pe = f_edge[y:y + th + 2 * pad, x:x + tw + 2 * pad]
                if float(np.std(pe)) < 0.42 or float(np.mean(pe)) < 0.30:
                    y0, y1 = max(0, y - th // 2), min(res.shape[0], y + th // 2 + 1)
                    x0, x1 = max(0, x - tw // 2), min(res.shape[1], x + tw // 2 + 1)
                    res[y0:y1, x0:x1] = -1.0
                    continue
                patch_rgb = cv2.cvtColor(frame_bgr[y:y + th + 2 * pad, x:x + tw + 2 * pad], cv2.COLOR_BGR2RGB).astype(np.float32)
                m_in = sa > max(16, int(sa_max * 0.4))
                m_out = sa < 10
                tcos = 1.0
                if tint_norm > 12.0 and np.count_nonzero(m_in) > 20 and np.count_nonzero(m_out) > 20:
                    delta = patch_rgb[m_in].mean(axis=0) - patch_rgb[m_out].mean(axis=0)
                    delta_c = delta - delta.mean()
                    dn = float(np.linalg.norm(delta_c))
                    tcos = float(np.dot(delta_c, stk_tint) / (dn * tint_norm)) if dn > 1.5 else 0.0
                if tint_norm <= 12.0 or tcos >= 0.45 or mx >= 0.62:
                    b_score, b_tcos = float(mx), float(tcos)
                    if b_score >= 0.65:
                        return b_score, b_tcos
                    break
                y0, y1 = max(0, y - th // 2), min(res.shape[0], y + th // 2 + 1)
                x0, x1 = max(0, x - tw // 2), min(res.shape[1], x + tw // 2 + 1)
                res[y0:y1, x0:x1] = -1.0
        return b_score, b_tcos

    fracs = [0.07, 0.085, 0.10, 0.115, 0.13, 0.145, 0.16, 0.175, 0.19, 0.205, 0.22, 0.24, 0.27, 0.30, 0.34, 0.38, 0.42]
    best_score, best_tcos = _scan(sticker_rgba, fracs)
    # Also check slight WhatsApp manual tilt (-8 deg / +8 deg) only if upright didn't match yet
    if best_score < 0.46:
        for deg in (-8, 8):
            rot = sticker_rgba.rotate(deg, expand=True, resample=Image.BICUBIC)
            rb = rot.getbbox()
            if rb:
                rot = rot.crop(rb)
            sc, tc = _scan(rot, [0.09, 0.12, 0.15, 0.18, 0.22, 0.27, 0.34])
            if sc > best_score:
                best_score, best_tcos = sc, tc
                if best_score >= 0.55:
                    break
    matched = (best_score >= 0.46 and (tint_norm <= 12.0 or best_tcos >= 0.50)) or (best_score >= 0.62)
    return matched, round(best_score, 3)

def make_jpeg_b64(img_rgb: Image.Image, max_side: int = 448, quality: int = 74) -> str:
    im = img_rgb.copy()
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def ffprobe_video(path: str):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height:stream_tags=rotate:format=duration",
           "-of", "json", path]
    data = json.loads(subprocess.check_output(cmd, timeout=20).decode("utf-8", errors="ignore"))
    st = (data.get("streams") or [{}])[0]
    w, h = int(st.get("width") or 0), int(st.get("height") or 0)
    if abs(int((st.get("tags") or {}).get("rotate") or 0)) in (90, 270):
        w, h = h, w
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    return w, h, dur


def compute_box(mw: int, mh: int, sw: int, sh: int, pos: str, scale: float = 0.18):
    scale = max(0.08, min(0.35, float(scale)))
    tw = max(44, int(round(mw * scale)))
    th = max(24, int(round(tw * (sh / float(max(1, sw))))))
    max_h = max(44, int(round(mh * 0.34)))
    if th > max_h:
        th = max_h
        tw = max(24, int(round(th * (sw / float(max(1, sh))))))
    margin = max(10, int(round(min(mw, mh) * 0.025)))
    pos = (pos or "bm").lower()
    if pos == "tl":
        x, y = margin, margin
    elif pos == "tr":
        x, y = max(0, mw - tw - margin), margin
    elif pos == "bl":
        x, y = margin, max(0, mh - th - margin)
    elif pos == "br":
        x, y = max(0, mw - tw - margin), max(0, mh - th - margin)
    else:  # bottom middle default
        x, y = max(0, (mw - tw) // 2), max(0, mh - th - margin)
    return x, y, tw, th


def main():
    r = requests.get(f"{GUARD_BASE}/api/media-job/{JOB_ID}", params={"t": JOB_TOKEN}, timeout=30)
    if not r.ok:
        print("Job fetch failed:", r.status_code, r.text[:200])
        sys.exit(1)
    job = r.json()
    kind = job.get("kind", "image")
    test_mode = bool(job.get("testMode"))
    stk_bytes = data_url_to_bytes(job.get("stickerDataUrl") or "")
    stk_rgba = trim_sticker_rgba(stk_bytes) if stk_bytes else None

    tmpdir = tempfile.mkdtemp(prefix="st_gh_")
    try:
        if test_mode:
            # Generate synthetic test video or photo + synthetic badge sticker if none given
            if stk_rgba is None:
                stk_rgba = Image.new("RGBA", (120, 48), (0, 163, 220, 235))
                ImageDraw.Draw(stk_rgba).rectangle([4, 4, 115, 43], outline=(255, 255, 255, 255), width=3)
            if kind == "video":
                in_path = os.path.join(tmpdir, "in.mp4")
                subprocess.run(
                    ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=navy:s=480x640:d=2",
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", in_path],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
                )
                with open(in_path, "rb") as f:
                    media_bytes = f.read()
            else:
                im0 = Image.new("RGB", (600, 800), (24, 34, 48))
                b0 = io.BytesIO()
                im0.save(b0, format="JPEG", quality=85)
                media_bytes = b0.getvalue()
        else:
            dl = requests.get(job["mediaUrl"], headers={"Origin": "https://web.whatsapp.com"}, timeout=45)
            dl.raise_for_status()
            media_bytes = decrypt_wa_media(dl.content, job["mediaKeyB64"], kind)

        # 1. Inspect (frames + own-sticker detection)
        has_stk, best_score = False, 0.0
        frames_b64 = []
        w = h = 0
        dur = 0.0

        if kind == "image":
            pil_im = ImageOps.exif_transpose(Image.open(io.BytesIO(media_bytes))).convert("RGB")
            w, h = pil_im.size
            bgr = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
            if job.get("stamp") and stk_rgba is not None:
                has_stk, best_score = detect_sticker_on_bgr(bgr, stk_rgba)
            if job.get("noWomen"):
                frames_b64 = [make_jpeg_b64(pil_im, 448, 74)]
        else:
            in_path = os.path.join(tmpdir, "in.mp4")
            with open(in_path, "wb") as f:
                f.write(media_bytes)
            w, h, dur = ffprobe_video(in_path)
            n = 1 if dur <= 0.1 else min(8, max(3, int(round(dur / 2.5)) + 1))
            start = min(0.25, dur * 0.05)
            end = max(start, dur - min(0.35, dur * 0.08))
            times = [0.0] if n == 1 else [start + (end - start) * i / (n - 1) for i in range(n)]
            bgr_frames = []
            for idx, t in enumerate(times):
                fp = os.path.join(tmpdir, f"f_{idx}.jpg")
                subprocess.run(
                    ["ffmpeg", "-y", "-ss", f"{t:.2f}", "-i", in_path, "-frames:v", "1",
                     "-vf", "scale='min(720,iw)':'min(720,ih)':force_original_aspect_ratio=decrease",
                     "-q:v", "4", fp],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
                )
                if os.path.exists(fp):
                    fr = cv2.imread(fp)
                    if fr is not None:
                        bgr_frames.append(fr)
            if job.get("stamp") and stk_rgba is not None and bgr_frames:
                idxs = sorted(set([0, len(bgr_frames) // 2, len(bgr_frames) - 1]))
                hits = 0
                for i in idxs:
                    m, sc = detect_sticker_on_bgr(bgr_frames[i], stk_rgba)
                    best_score = max(best_score, sc)
                    if m:
                        hits += 1
                has_stk = (hits >= 2) or (hits >= 1 and best_score >= 0.72) or (len(idxs) == 1 and hits == 1)
            if job.get("noWomen"):
                for fr in bgr_frames:
                    rgb = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                    frames_b64.append(make_jpeg_b64(rgb, 448, 72))

        # 2. Report inspect result to Link Guard (which runs CF Workers AI women check & decides)
        ri = requests.post(
            f"{GUARD_BASE}/api/media-job/{JOB_ID}/inspect",
            params={"t": JOB_TOKEN},
            json={
                "has_sticker": has_stk,
                "sticker_score": round(best_score, 3),
                "width": w,
                "height": h,
                "duration": round(dur, 2),
                "frames": frames_b64,
            },
            timeout=60,
        )
        ri.raise_for_status()
        dec = ri.json()
        print("Inspect decision:", dec)
        if dec.get("action") != "stamp" or stk_rgba is None:
            return

        # 3. Stamp bottom-middle (or chosen pos) & upload stamped media straight back to Link Guard
        pos = dec.get("pos") or job.get("pos") or "bm"
        if kind == "image":
            pil_im = ImageOps.exif_transpose(Image.open(io.BytesIO(media_bytes))).convert("RGBA")
            mw, mh = pil_im.size
            x, y, tw, th = compute_box(mw, mh, stk_rgba.size[0], stk_rgba.size[1], pos)
            pil_im.alpha_composite(stk_rgba.resize((tw, th), Image.LANCZOS), (x, y))
            out_rgb = pil_im.convert("RGB")
            buf = io.BytesIO()
            out_rgb.save(buf, format="JPEG", quality=86, optimize=True)
            out_bytes = buf.getvalue()
            thumb_b64 = make_jpeg_b64(out_rgb, 160, 68)
            mime, ow, oh, secs = "image/jpeg", mw, mh, 0
        else:
            in_path = os.path.join(tmpdir, "in.mp4")
            stk_path = os.path.join(tmpdir, "stk.png")
            out_path = os.path.join(tmpdir, "out.mp4")
            thumb_path = os.path.join(tmpdir, "thumb.jpg")
            x, y, tw, th = compute_box(w, h, stk_rgba.size[0], stk_rgba.size[1], pos)
            stk_rgba.resize((tw, th), Image.LANCZOS).save(stk_path, format="PNG")
            base_cmd = [
                "ffmpeg", "-y", "-i", in_path, "-i", stk_path,
                "-filter_complex", f"[0:v][1:v]overlay={x}:{y}:format=auto,scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
            ]
            r1 = subprocess.run(base_cmd + ["-c:a", "copy", out_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            if r1.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) < 1000:
                subprocess.run(base_cmd + ["-c:a", "aac", "-b:a", "128k", out_path], check=True, timeout=120)
            subprocess.run(
                ["ffmpeg", "-y", "-ss", "0.1", "-i", out_path, "-frames:v", "1",
                 "-vf", "scale='min(160,iw)':'min(160,ih)':force_original_aspect_ratio=decrease", "-q:v", "6", thumb_path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
            )
            thumb_b64 = base64.b64encode(open(thumb_path, "rb").read()).decode("ascii") if os.path.exists(thumb_path) else ""
            out_bytes = open(out_path, "rb").read()
            ow, oh, odur = ffprobe_video(out_path)
            mime, secs = "video/mp4", max(1, int(round(odur or dur)))

        ru = requests.post(
            f"{GUARD_BASE}/api/media-job/{JOB_ID}/upload",
            params={"t": JOB_TOKEN},
            data=out_bytes,
            headers={
                "Content-Type": mime,
                "x-mime": mime,
                "x-width": str(ow),
                "x-height": str(oh),
                "x-seconds": str(secs),
                "x-thumb-b64": thumb_b64,
            },
            timeout=90,
        )
        ru.raise_for_status()
        print("Upload result:", ru.json())
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
