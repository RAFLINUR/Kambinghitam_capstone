from flask import Flask, render_template, request, url_for, jsonify, session, redirect
import os
import cv2
from dotenv import load_dotenv
from authlib.integrations.flask_client import OAuth
# from groq import Groq
from flask_mysqldb import MySQL
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.preprocessing import kalibrasi_warna
from utils.sam_utils import segmentasi_dinding_sam
from utils.visualization import terapkan_warna_dinding

# --------------------------------------------
# KONFIGURASI APLIKASI
# --------------------------------------------
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-key")

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# --------------------------------------------
# KONFIGURASI MYSQL
# --------------------------------------------
app.config["MYSQL_HOST"] = os.getenv("MYSQL_HOST")
app.config["MYSQL_USER"] = os.getenv("MYSQL_USER")
app.config["MYSQL_PASSWORD"] = os.getenv("MYSQL_PASSWORD")
app.config["MYSQL_DB"] = os.getenv("MYSQL_DB")

mysql = MySQL(app)

# --------------------------------------------
# OAuth Google
# --------------------------------------------
oauth = OAuth(app)

google = oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"}, # mengambil email dan profile user
)

# --------------------------------------------
# Client Groq (Chatbot)
# --------------------------------------------
# client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# --------------------------------------------
# HELPER: GET / CREATE USER/Mengecek apakah user sudah ada di db atau belum
# --------------------------------------------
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

# --------------------------------------------
# ROUTE: LOGIN PAGE
# --------------------------------------------
@app.route("/")
def login_page():
    if "user" in session:
        return redirect("/dashboard")
    return render_template("login.html")

# --------------------------------------------
# ROUTE: LOGIN GOOGLE
# --------------------------------------------
@app.route("/login")
def login():
    redirect_uri = url_for("auth_callback", _external=True)
    return google.authorize_redirect(
        redirect_uri, prompt="select_account", max_age=0
    )

# --------------------------------------------
# ROUTE: CALLBACK GOOGLE
# --------------------------------------------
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

    return redirect("/dashboard")

# --------------------------------------------
# ROUTE: DASHBOARD
# --------------------------------------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")
    return render_template("index.html", user=session["user"])

# --------------------------------------------
# ROUTE: UPLOAD & PROSES FOTO
# --------------------------------------------
@app.route("/upload", methods=["POST"])
def upload_file():
    if "user" not in session:
        return redirect("/")

    try:
        file = request.files.get("file")
        if not file or file.filename == "":
            return "Tidak ada file yang diupload!", 400

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        # Preprocessing
        kalibrasi_path = kalibrasi_warna(filepath)

        # Segmentasi (RETURN: segmentasi_path, mask_ndarray)
        segmentasi_path, mask = segmentasi_dinding_sam(kalibrasi_path)

        # SIMPAN MASK KE FILE (PATH PASTI)
        mask_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            f"mask_sam_{os.path.basename(kalibrasi_path)}"
        )
        cv2.imwrite(mask_path, mask)

        # Warna awal
        hex_color = request.form.get("color", "#ffffff")
        warna_rgb = tuple(int(hex_color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))

        # Pewarnaan pertama
        hasil_path = terapkan_warna_dinding(
            kalibrasi_path,
            mask,
            warna_rgb
        )

        # SIMPAN KE SESSION (STRING ONLY)
        session["original_path"] = kalibrasi_path
        session["mask_path"] = mask_path
        session["last_result_path"] = hasil_path

        return render_template(
            "result.html",
            original_image=url_for("static", filename=f"uploads/{os.path.basename(filepath)}"),
            kalibrasi_image=url_for("static", filename=f"uploads/{os.path.basename(kalibrasi_path)}"),
            segmentasi_image=url_for("static", filename=f"uploads/{os.path.basename(segmentasi_path)}"),
            hasil_image=url_for("static", filename=f"uploads/{os.path.basename(hasil_path)}"),
            warna_hex=hex_color,
            warna_rgb=warna_rgb,
            user=session["user"],
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Terjadi error: {e}", 500

# --------------------------------------------
# ROUTE: RECOLOR
# --------------------------------------------
@app.route("/recolor", methods=["POST"])
def recolor():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    original_path = session.get("original_path")
    mask_path = session.get("mask_path") # mengambil mask dari session

    if not original_path or not mask_path:
        return jsonify({"error": "Session expired"}), 400

    data = request.get_json() # ambil warna baru
    hex_color = data.get("color", "#ffffff") 

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    warna_rgb = tuple(int(hex_color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4)) # mengubah warna hex menjadi rgb

    hasil_path = terapkan_warna_dinding(
        original_path,
        mask,
        warna_rgb
    )

    session["last_result_path"] = hasil_path

    return jsonify({
        "hasil_image": url_for("static", filename=f"uploads/{os.path.basename(hasil_path)}"),
        "warna_rgb": warna_rgb
    })

# --------------------------------------------
# ROUTE: CHATBOT
# --------------------------------------------

@app.route("/chat")
def chat_page():
    if "user" not in session:
        return redirect("/")
    
    history = session.get("chat_history", [])
    return render_template("chat.html", history=history, user=session["user"])


# --------------------------------------------
# CHATBOT RULE BASED (TF-IDF + DATASET JSON)
# --------------------------------------------

# Load dataset chatbot
with open("dataset_vcolor.json", encoding="utf-8") as f:
    intents = json.load(f)["intents"]

patterns = []
responses = []

for intent in intents:
    for p in intent["patterns"]:
        patterns.append(p)
        responses.append(intent["responses"][0])

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(patterns)

def rule_chatbot(user_message):
    user_message = user_message.lower()

    # Hitung similarity
    user_vec = vectorizer.transform([user_message])
    similarity = cosine_similarity(user_vec, X).flatten()
    idx = similarity.argmax()

    if similarity[idx] < 0.35:
        return "Maaf, saya belum mengerti. Coba jelaskan dengan kalimat lain 😊"

    return responses[idx]


@app.route("/api/chat", methods=["POST"])
def chat_api():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json()
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Pesan kosong"}), 400

    # --- gunakan rule based chatbot ---
    bot_reply = rule_chatbot(user_message)

    # Simpan riwayat chat ke session
    history = session.get("chat_history", [])
    history.append({"user": user_message, "bot": bot_reply})
    session["chat_history"] = history

    return jsonify({"reply": bot_reply})

# --------------------------------------------
# ROUTE: LOGOUT
# --------------------------------------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# --------------------------------------------
# MAIN
# --------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
