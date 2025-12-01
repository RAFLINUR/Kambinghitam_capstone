from flask import Flask, render_template, request, url_for
import os
from utils.preprocessing import kalibrasi_warna
from utils.sam_utils import segmentasi_dinding_sam
from utils.visualization import terapkan_warna_dinding

# --------------------------------------------
# KONFIGURASI APLIKASI
# --------------------------------------------
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


# --------------------------------------------
# ROUTE: Halaman utama
# --------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')


# --------------------------------------------
# ROUTE: Upload dan proses foto
# --------------------------------------------
@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        # --- 1️⃣ Ambil file upload ---
        file = request.files.get('file')
        if not file or file.filename == '':
            return "Tidak ada file yang diupload!", 400

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        # --- 2️⃣ Jalankan kalibrasi warna ---
        kalibrasi_path = kalibrasi_warna(filepath)

        # --- 3️⃣ Segmentasi area dinding ---
        segmentasi_path, mask = segmentasi_dinding_sam(kalibrasi_path)

        # --- 4️⃣ Ambil warna pilihan user dari form ---
        hex_color = request.form.get("color", "#ffffff")  # default putih
        warna_rgb = tuple(int(hex_color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))

        # --- 5️⃣ Terapkan warna ke area dinding ---
        hasil_path = terapkan_warna_dinding(kalibrasi_path, mask, warna_rgb)

        # --- 6️⃣ Kirim hasil ke halaman result.html ---
        return render_template(
    "result.html",
    original_image=url_for('static', filename=f'uploads/{os.path.basename(filepath)}'),
    kalibrasi_image=url_for('static', filename=f'uploads/{os.path.basename(kalibrasi_path)}'),
    segmentasi_image=url_for('static', filename=f'uploads/{os.path.basename(segmentasi_path)}'),
    hasil_image=url_for('static', filename=f'uploads/{os.path.basename(hasil_path)}'),
    warna_hex=hex_color,
    warna_rgb=warna_rgb
)


    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Terjadi error: {e}", 500


# --------------------------------------------
# MAIN PROGRAM
# --------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
