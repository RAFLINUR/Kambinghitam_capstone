import cv2
import numpy as np
import os
from datetime import datetime

def apply_tone_mapping(base_img, colored_img, mask, alpha=0.7):
    """Blend warna cat ke dinding dengan adaptasi pencahayaan dari gambar asli."""
    # Pastikan input dalam float 0–1
    base_float = base_img.astype(np.float32) / 255.0
    color_float = colored_img.astype(np.float32) / 255.0

    # Ambil peta kecerahan dari gambar asli (LAB channel L)
    lab = cv2.cvtColor(base_img, cv2.COLOR_RGB2LAB)
    L, _, _ = cv2.split(lab)
    # Normalisasi jadi 0.5–1.2 biar terang tetap terang, gelap tetap gelap
    light_map = cv2.normalize(L.astype(np.float32), None, 0.5, 1.2, cv2.NORM_MINMAX)
    light_map_3d = np.repeat(light_map[:, :, None], 3, axis=2)  # ubah jadi 3 channel

    # Konversi mask ke 3 channel juga
    mask3 = np.repeat(mask[:, :, None], 3, axis=2).astype(np.float32)

    # Blend adaptif: warna mengikuti pencahayaan asli
    blended = base_float.copy()
    blended = (
        (1 - alpha * mask3) * base_float +
        alpha * mask3 * color_float * light_map_3d
    )

    # Kembalikan ke uint8 0–255
    return np.clip(blended * 255, 0, 255).astype(np.uint8)


def terapkan_warna_dinding(image_path, mask, warna_rgb):
    """
    Terapkan warna cat pada area dinding berdasarkan mask.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError("Gagal membaca gambar di terapkan_warna_dinding: " + image_path)

    # Pastikan ukuran mask sesuai
    mask_resized = cv2.resize(mask.astype(np.uint8), (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask_bin = (mask_resized > 0).astype(np.uint8)

    # Konversi ke RGB
    base_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    overlay = np.zeros_like(base_rgb, dtype=np.uint8)
    overlay[:, :] = warna_rgb

    # Blend adaptif
    hasil_rgb = apply_tone_mapping(base_rgb, overlay, mask_bin, alpha=0.6)

    hasil_bgr = cv2.cvtColor(hasil_rgb, cv2.COLOR_RGB2BGR)
    ts = datetime.now().strftime("%Y%m%d%H%M%S%f")
    outname = os.path.splitext(os.path.basename(image_path))[0] + f"_hasil_{ts}.jpg"
    outpath = os.path.join("static", "uploads", outname)
    cv2.imwrite(outpath, hasil_bgr)

    return outpath
