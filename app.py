from flask import Flask, render_template, request, url_for, jsonify, session, redirect
from authlib.integrations.flask_client import OAuth
from flask_cors import CORS
from sqlalchemy import func
from model import User, Rating, db
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.middleware.proxy_fix import ProxyFix
from dotenv import load_dotenv
from functools import wraps
from PIL import Image
import json
import uuid
import cv2
import os

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from utils.sentiment import analyze_sentiment
from utils.preprocessing import kalibrasi_warna
from utils.sam_utils import segmentasi_dinding_sam
from utils.visualization import terapkan_warna_dinding

# =====================================================
# KONFIGURASI APLIKASI
# =====================================================
load_dotenv()

app = Flask(__name__)
CORS(app)
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-key")

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# =====================================================
# KONFIGURASI SQLALCHEMY
# =====================================================
db_user = os.getenv("MYSQL_USER")
db_password = os.getenv("MYSQL_PASSWORD")
db_host = os.getenv("MYSQL_HOST")
db_name = os.getenv("MYSQL_DB")

app.config["SQLALCHEMY_DATABASE_URI"] = f"mysql+pymysql://{db_user}:{db_password}@{db_host}/{db_name}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)


def admin_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not session.get("is_admin"):
            return redirect("/admin/login")
        return f(*args, **kwargs)
    return wrapper


# =====================================================
# HELPER FUNCTION
# =====================================================
def hex_to_rgb(hex_color: str):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def hitung_komposisi_cat(r, g, b):
    """
    Estimasi komposisi campuran cat
    berbasis RGB (pendekatan matematis)
    """
    r_n = r / 255
    g_n = g / 255
    b_n = b / 255

    hitam = 1 - max(r_n, g_n, b_n)
    putih = min(r_n, g_n, b_n)

    merah = max(r_n - putih, 0)
    kuning = max(g_n - putih, 0)
    biru = max(b_n - putih, 0)

    total = merah + kuning + biru + hitam + putih

    def persen(x):
        return round((x / total) * 100) if total > 0 else 0

    return {
        "putih": persen(putih),
        "merah": persen(merah),
        "kuning": persen(kuning),
        "hitam": persen(hitam)
    }

# =====================================================
# OAUTH GOOGLE
# =====================================================
oauth = OAuth(app)

google = oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)

# =====================================================
# USER HELPER
# =====================================================
def get_or_create_user(user_info):
    email = user_info.get("email")
    user = User.query.filter_by(email=email).first()

    if user:
        print(user.id)
    else:
        new_user = User(
            google_id=user_info.get("sub"),
            name=user_info.get("name"),
            email=email,
            picture=user_info.get("picture")
        )
        db.session.add(new_user)
        db.session.commit()
        return new_user.id

# =====================================================
# ROUTES AUTH
# =====================================================
@app.route("/", methods=["GET", "POST"])
def login_page():
    if "user" in session:
        return redirect("/dashboard")

    error = None

    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        user = User.query.filter_by(email=email).first()

        if user and user.password and check_password_hash(user.password, password):
            session["user"] = {
                "id": user.id,
                "name": user.name,
                "email": user.email,
                "picture": user.picture if user.picture else "https://ui-avatars.com/api/?name=" + user.name,
            }
            session["user_id"] = user.id
            return redirect("/dashboard")
        else:
            error = "Email atau Password salah!"

    return render_template("login.html", error=error)

@app.route("/auth/google") 
def google_login():
    redirect_uri = url_for("auth_callback", _external=True)
    return google.authorize_redirect(redirect_uri, prompt="select_account", max_age=0)

@app.route("/register", methods=["GET", "POST"])
def register():
    if "user" in session:
        return redirect("/dashboard")

    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]
        
        # Hash password sebelum disimpan
        hashed_password = generate_password_hash(password)

        existing_user = User.query.filter_by(email=email).first()
        
        if existing_user:
            return render_template("register.html", error="Email sudah terdaftar!")

        new_user = User(
            name=name,
            email=email,
            password=hashed_password,
            picture="https://ui-avatars.com/api/?name=" + name
        )
        db.session.add(new_user)
        db.session.commit()

        return redirect("/") # Redirect ke login page

    return render_template("register.html")

@app.route("/auth/callback")
def auth_callback():
    token = google.authorize_access_token()
    resp = google.get("https://openidconnect.googleapis.com/v1/userinfo")
    user_info = resp.json()

    user_id = get_or_create_user(user_info)

    session["user"] = {
        "id": user_id,
        "name": user_info.get("name"),
        "email": user_info.get("email"),
        "picture": user_info.get("picture"),
    }

    # 🔥 TAMBAHAN PENTING
    session["user_id"] = user_id

    return redirect("/dashboard")

#  Admin Login
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        user = User.query.filter_by(email=email, role="admin").first()

        if not user:
            return render_template("admin_login.html", error="Admin tidak ditemukan")

        if not check_password_hash(user.password, password):
            return render_template("admin_login.html", error="Password salah")

        session["admin_id"] = user.id
        session["admin_name"] = user.name
        session["is_admin"] = True

        return redirect("/admin/dashboard")

    return render_template("admin_login.html")

# admin dashboard
@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():

    # -------------------------------
    # TOTAL DATA
    # -------------------------------
    total_users = db.session.query(func.count(User.id)).scalar()
    total_ratings = db.session.query(func.count(Rating.id)).scalar()

    # -------------------------------
    # HITUNG RATING PER BINTANG
    # (WAJIB UNTUK GRAFIK RATING)
    # -------------------------------
    star_1 = Rating.query.filter_by(rating=1).count()
    star_2 = Rating.query.filter_by(rating=2).count()
    star_3 = Rating.query.filter_by(rating=3).count()
    star_4 = Rating.query.filter_by(rating=4).count()
    star_5 = Rating.query.filter_by(rating=5).count()

    # -------------------------------
    # DETAIL RATING USER
    # -------------------------------
    ratings = Rating.query.order_by(Rating.created_at.desc()).all()

    # -------------------------------
    # ANALISIS SENTIMEN TEKS
    # -------------------------------
    sentiment_summary = {
        "Positif": 0,
        "Negatif": 0,
        "Netral": 0
    }

    for r in ratings:
        r.sentiment = analyze_sentiment(r.feedback)
        sentiment_summary[r.sentiment] += 1

    # -------------------------------
    # KIRIM KE TEMPLATE
    # -------------------------------
    return render_template(
        "admin_dashboard.html",

        # summary
        total_users=total_users,
        total_ratings=total_ratings,

        # grafik rating
        star_1=star_1,
        star_2=star_2,
        star_3=star_3,
        star_4=star_4,
        star_5=star_5,

        # tabel & sentimen
        ratings=ratings,
        sentiment_summary=sentiment_summary
    )

# =====================================================
# ROUTES RATING USER
# =====================================================
@app.route("/rating", methods=["GET", "POST"])
def rating():
    if "user_id" not in session:
        return redirect("/login")

    if request.method == "POST":
        rating_val = int(request.form["rating"])
        feedback = request.form.get("feedback")
        user_id = session["user_id"]

        existing = Rating.query.filter_by(user_id=user_id).first()

        if existing:
            existing.rating = rating_val
            existing.feedback = feedback
        else:
            new_rating = Rating(user_id=user_id, rating=rating_val, feedback=feedback)
            db.session.add(new_rating)

        db.session.commit()
        return redirect("/dashboard")

    return render_template("rating.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# =====================================================
# DASHBOARD
# =====================================================
@app.route("/dashboard")
def dashboard():
    data = db.session.query(Rating.rating, func.count(Rating.rating))\
            .group_by(Rating.rating)\
            .order_by(Rating.rating).all()

    ratings = [row[0] for row in data]
    counts = [row[1] for row in data]

    # Rata-rata rating
    avg_rating = db.session.query(func.avg(Rating.rating)).scalar() or 0

    # Total user yang memberi rating
    total_user = db.session.query(func.count(func.distinct(Rating.user_id))).scalar() or 0

    return render_template(
        "index.html",
        ratings=ratings,
        counts=counts,
        avg_rating=round(avg_rating, 2),
        total_user=total_user,
        user=session.get("user")
    )

# =====================================================
# UPLOAD & SIMULASI AWAL
# =====================================================
@app.route("/upload", methods=["POST"])
def upload_file():
    if "user" not in session:
        return redirect("/")

    file = request.files.get("file")
    if not file or file.filename == "":
        return "Tidak ada file!", 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    try:
        with Image.open(filepath) as img:
            max_size = 640
            if img.width > max_size or img.height > max_size:
                img.thumbnail((max_size, max_size))
                img.save(filepath)
                print(f"[INFO] Gambar di-resize ke: {img.size}")
    except Exception as e:
        print(f"[ERROR] Gagal resize gambar: {e}")
    # -------------------------------

    kalibrasi_path = kalibrasi_warna(filepath)
    segmentasi_path, mask = segmentasi_dinding_sam(kalibrasi_path)
    
    mask_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        f"mask_{os.path.basename(kalibrasi_path)}"
    )
    cv2.imwrite(mask_path, mask)

    hex_color = request.form.get("color", "#ffffff")
    warna_rgb = hex_to_rgb(hex_color)

    hasil_path = terapkan_warna_dinding(
        kalibrasi_path,
        mask,
        warna_rgb
    )

    session["original_path"] = kalibrasi_path
    session["mask_path"] = mask_path
    session["last_result_path"] = hasil_path

    return render_template(
        "result.html",
        original_image=url_for("static", filename=f"uploads/{os.path.basename(filepath)}"),
        hasil_image=url_for("static", filename=f"uploads/{os.path.basename(hasil_path)}"),
        warna_hex=hex_color,
        warna_rgb=warna_rgb,
        user=session["user"],
    )

# =====================================================
# RECOLOR (AJAX)
# =====================================================
@app.route("/recolor", methods=["POST"])
def recolor():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    original_path = session.get("original_path")
    mask_path = session.get("mask_path")

    data = request.get_json()
    hex_color = data.get("color", "#ffffff")
    warna_rgb = hex_to_rgb(hex_color)

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    hasil_path = terapkan_warna_dinding(
        original_path,
        mask,
        warna_rgb
    )

    session["last_result_path"] = hasil_path

    return jsonify({
        "hasil_image": url_for("static", filename=f"uploads/{os.path.basename(hasil_path)}"),
        "warna_hex": hex_color,
        "warna_rgb": warna_rgb
    })

# =====================================================
# KOMPOSISI WARNA CAT (FITUR BARU)
# =====================================================
@app.route("/color-composition", methods=["POST"])
def color_composition():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json()
    r = int(data.get("r"))
    g = int(data.get("g"))
    b = int(data.get("b"))

    return jsonify(hitung_komposisi_cat(r, g, b))
# =====================================================
# CHATBOT (RULE BASED)
# =====================================================
@app.route("/chat")
def chat_page():
    if "user" not in session:
        return redirect("/")
    history = session.get("chat_history", [])
    return render_template("chat.html", history=history, user=session["user"])

with open("dataset_vcolor.json", encoding="utf-8") as f:
    intents = json.load(f)["intents"]

patterns, responses = [], []
for intent in intents:
    for p in intent["patterns"]:
        patterns.append(p.lower())
        responses.append(intent["responses"][0])


vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(patterns)

def rule_chatbot(user_message):
    user_message = user_message.lower()
    user_vec = vectorizer.transform([user_message])
    similarity = cosine_similarity(user_vec, X).flatten()
    idx = similarity.argmax()

    if similarity[idx] < 0.25:
        return "Maaf, saya belum memahami pertanyaan itu. Bisa dijelaskan lagi? 😊"

    return responses[idx]

@app.route("/api/chat", methods=["POST"])
def chat_api():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json()
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "Pesan kosong"}), 400

    bot_reply = rule_chatbot(user_message)

    history = session.get("chat_history", [])
    history.append({"user": user_message, "bot": bot_reply})
    session["chat_history"] = history

    return jsonify({"reply": bot_reply})

# =====================================================
# API KHUSUS FLUTTER (Mobile Integration)
# =====================================================

@app.route("/api/mobile/process", methods=["POST"])
def mobile_process():
    if 'file' not in request.files:
        return jsonify({"error": "File tidak ditemukan"}), 400
    
    file = request.files['file']
    hex_color = request.form.get('color', '#FFFFFF')
    
    if file.filename == '':
        return jsonify({"error": "Nama file kosong"}), 400

    ext = os.path.splitext(file.filename)[1]
    if not ext:
        ext = ".jpg" 
        
    # 2. Buat nama acak baru (contoh: a1b2c3d4.jpg)
    unique_filename = f"{uuid.uuid4().hex}{ext}"
    
    # 3. Simpan dengan nama unik tersebut
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
    file.save(filepath)
    # =======================================================

    # Resize gambar (Penting untuk performa)
    from PIL import Image
    try:
        with Image.open(filepath) as img:
            max_size = 640
            if img.width > max_size or img.height > max_size:
                img.thumbnail((max_size, max_size))
                img.save(filepath)
    except Exception as e:
        print(f"[ERROR] Gagal resize: {e}")

    try:
        # Proses AI menggunakan file yang BARU (unique_filename)
        kalibrasi_path = kalibrasi_warna(filepath)
        segmentasi_path, mask = segmentasi_dinding_sam(kalibrasi_path)
        
        # Simpan mask dengan nama yang sesuai file unik
        mask_filename = f"mask_{os.path.basename(kalibrasi_path)}"
        mask_path = os.path.join(app.config["UPLOAD_FOLDER"], mask_filename)
        cv2.imwrite(mask_path, mask)

        # Proses Pewarnaan
        warna_rgb = hex_to_rgb(hex_color)
        hasil_path = terapkan_warna_dinding(kalibrasi_path, mask, warna_rgb)
        
        # Ambil nama file bersih dari path (ini pasti unik sekarang)
        clean_filename = os.path.basename(kalibrasi_path) # ID Unik (Source)
        hasil_filename = os.path.basename(hasil_path)     # ID Unik (Result)

        return jsonify({
            "result_url": url_for("static", filename=f"uploads/{hasil_filename}", _external=True),
            "original_url": url_for("static", filename=f"uploads/{clean_filename}", _external=True),
            
            # PENTING: ID yang dikirim ke Flutter sekarang adalah ID Unik
            # Sehingga Riwayat 1 punya ID "abc.jpg", Riwayat 2 punya ID "xyz.jpg"
            "mask_id": clean_filename,   
            "source_id": clean_filename 
        })

    except Exception as e:
        print(f"[ERROR Mobile Process]: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/mobile/recolor", methods=["POST"])
def mobile_recolor():
    """
    Endpoint untuk fitur ganti warna di halaman Result Flutter
    """
    try:
        data = request.get_json()
        
        # Flutter mengirim: mask_id, source_id, color
        # Karena kita pakai filename sebagai ID, kita ambil dari source_id
        filename = data.get("source_id")
        hex_color = data.get("color", "#FFFFFF")

        original_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        mask_path = os.path.join(app.config["UPLOAD_FOLDER"], f"mask_{filename}")

        if not os.path.exists(original_path) or not os.path.exists(mask_path):
            return jsonify({"error": "File gambar asal/mask tidak ditemukan"}), 404

        # Proses Recolor
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        warna_rgb = hex_to_rgb(hex_color)
        hasil_path = terapkan_warna_dinding(original_path, mask, warna_rgb)
        hasil_filename = os.path.basename(hasil_path)

        return jsonify({
            "result_url": url_for("static", filename=f"uploads/{hasil_filename}", _external=True)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)