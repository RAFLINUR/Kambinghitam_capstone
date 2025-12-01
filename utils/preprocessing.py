import cv2
import numpy as np
import os
# from sklearn_extra.cluster import KMedoids


def kalibrasi_warna(image_path):
    """Kalibrasi warna s
    ederhana menggunakan CLAHE (perbaikan pencahayaan)."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Gagal membaca gambar: {image_path}")

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge((l_eq, a, b))
    hasil = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

    out_path = os.path.join("static/uploads", "kalibrasi_debug.png")
    cv2.imwrite(out_path, hasil)
    print(f"[DEBUG] Kalibrasi disimpan di {out_path}")
    return out_path