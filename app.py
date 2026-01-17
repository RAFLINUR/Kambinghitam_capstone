from flask import Flask, render_template, request, url_for, jsonify, session, redirect
import os
import cv2
from dotenv import load_dotenv
from authlib.integrations.flask_client import OAuth
from flask_mysqldb import MySQL
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.preprocessing import kalibrasi_warna
from utils.sam_utils import segmentasi_dinding_sam
from utils.visualization import terapkan_warna_dinding

# =====================================================
# KONFIGURASI APLIKASI
# =====================================================
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-key")

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# =====================================================
# KONFIGURASI MYSQL
# =====================================================
app.config["MYSQL_HOST"] = os.getenv("MYSQL_HOST")
app.config["MYSQL_USER"] = os.getenv("MYSQL_USER")
app.config["MYSQL_PASSWORD"] = os.getenv("MYSQL_PASSWORD")
app.config["MYSQL_DB"] = os.getenv("MYSQL_DB")

mysql = MySQL(app)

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
    cur = mysql.connection.cursor()
    cur.execute("SELECT id FROM users WHERE email = %s", (user_info["email"],))
    user = cur.fetchone()

    if user:
        user_id = user[0]
    else:
        cur.execute(
            """
            INSERT INTO users (google_id, name, email, picture)
            VALUES (%s, %s, %s, %s)
            """,
            (
                user_info.get("sub"),
                user_info.get("name"),
                user_info.get("email"),
                user_info.get("picture"),
            ),
        )
        mysql.connection.commit()
        user_id = cur.lastrowid

    cur.close()
    return user_id

# =====================================================
# ROUTES AUTH
# =====================================================
@app.route("/")
def login_page():
    if "user" in session:
        return redirect("/dashboard")
    return render_template("login.html")


@app.route("/login")
def login():
    redirect_uri = url_for("auth_callback", _external=True)
    return google.authorize_redirect(redirect_uri, prompt="select_account", max_age=0)


@app.route("/auth/callback")
def auth_callback():
    google.authorize_access_token()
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

# =====================================================
# ROUTES RATING USER
# =====================================================
@app.route("/rating", methods=["GET", "POST"])
def rating():
    if "user_id" not in session:
        return redirect("/login")

    cur = mysql.connection.cursor()

    if request.method == "POST":
        rating = int(request.form["rating"])
        feedback = request.form.get("feedback")

        cur.execute(
            "SELECT id FROM ratings WHERE user_id=%s",
            (session["user_id"],)
        )
        existing = cur.fetchone()

        if existing:
            cur.execute("""
                UPDATE ratings 
                SET rating=%s, feedback=%s 
                WHERE user_id=%s
            """, (rating, feedback, session["user_id"]))
        else:
            cur.execute("""
                INSERT INTO ratings (user_id, rating, feedback)
                VALUES (%s,%s,%s)
            """, (session["user_id"], rating, feedback))

        mysql.connection.commit()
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
    cur = mysql.connection.cursor()

    # ambil data grafik rating
    cur.execute("""
        SELECT rating, COUNT(*) 
        FROM ratings 
        GROUP BY rating
        ORDER BY rating
    """)
    data = cur.fetchall()

    ratings = [row[0] for row in data]
    counts = [row[1] for row in data]

    # rata-rata rating
    cur.execute("SELECT AVG(rating) FROM ratings")
    avg_rating = cur.fetchone()[0]

    # total user yang memberi rating
    cur.execute("SELECT COUNT(DISTINCT user_id) FROM ratings")
    total_user = cur.fetchone()[0]

    return render_template(
        "index.html",
        ratings=ratings,
        counts=counts,
        avg_rating=round(avg_rating, 2) if avg_rating else 0,
        total_user=total_user,
        user=session.get("user")  # boleh None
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
# MAIN
# =====================================================
if __name__ == "__main__":
    app.run(debug=True)
