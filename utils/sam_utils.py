import cv2
import numpy as np
import os

_model = None

def _get_model():
    """Lazy load Ultralytics SAM model (baru di-load saat dibutuhkan)."""
    global _model
    if _model is None:
        print("[SAM] Loading model MobileSAM...")
        from ultralytics import SAM  # Import DI DALAM fungsi, bukan di awal file
        _model = SAM('mobile_sam.pt')
        print("[SAM] Model loaded.")
    return _model


def segmentasi_dinding_sam(image_path):

    print(f"[SAM] Memproses: {image_path}")
    
    # 1. Baca gambar
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Gambar tidak ditemukan")
    h, w = img.shape[:2]

    # 2. Load model baru jika belum
    model = _get_model()

    # 3. Prediksi SAM
    results = model(image_path)

    # 4. Mask default (kosong)
    final_mask = np.zeros((h, w), dtype=np.uint8)

    # 5. Ambil mask dengan area terbesar
    if results[0].masks is not None:
        masks = results[0].masks.data.cpu().numpy()

    max_area = 0
    for mask in masks:

        # 1. Pastikan mask boolean → uint8
        if mask.dtype == bool:
            mask = mask.astype("uint8")

        # 2. Resize mask
        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # 3. Binarize (pastikan full 0/255)
        mask_binary = (mask_resized > 0).astype(np.uint8) * 255

        area = np.sum(mask_binary > 0)
        ratio = area / (w * h)

        if area > max_area and ratio < 0.95:
            max_area = area
            final_mask = mask_binary


    # 6. Haluskan
    final_mask = cv2.GaussianBlur(final_mask, (5, 5), 0)

    # 7. Simpan output mask
    dir_name = os.path.dirname(image_path)
    base_name = os.path.basename(image_path)
    filename_mask = f"mask_sam_{base_name}"
    save_path = os.path.join(dir_name, filename_mask)

    cv2.imwrite(save_path, final_mask)

    print(f"[SAM] Selesai. Mask disimpan di: {save_path}")

    return save_path, final_mask
