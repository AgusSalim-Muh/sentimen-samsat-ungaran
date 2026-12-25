import os
import re
import joblib
from flask import Flask, render_template_string, request

app = Flask(__name__)

# Path model hasil pelatihan notebook
MODEL_PATH = os.path.join("model", "model_nb.pkl")
VEC_PATH = os.path.join("model", "vectorizer.pkl")

SAMSAT_MAPS_URL = "https://www.google.com/maps/place/SAMSAT+Ungaran/@-7.1300719,110.4112408,17z/data=!4m8!3m7!1s0x2e7088a56700d78b:0x45d3f92c23e66e8d!8m2!3d-7.1300719!4d110.4138157!9m1!1b1!16s%2Fg%2F11cjj7x8bk?entry=ttu"

model_state = {
    "model": None,
    "vectorizer": None,
    "status": "File model .pkl belum ditemukan di folder model/.",
    "status_type": "danger"
}

def preprocess_text(text):
    """Preprocessing yang sama persis dengan saat pelatihan di notebook."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_saved_model():
    """Muat model_nb.pkl dan vectorizer.pkl secara otomatis saat server dijalankan."""
    if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
        model_state["model"] = joblib.load(MODEL_PATH)
        model_state["vectorizer"] = joblib.load(VEC_PATH)
        model_state["status"] = "Model Naive Bayes aktif & siap digunakan"
        model_state["status_type"] = "success"

load_saved_model()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Analisis Sentimen SAMSAT Ungaran | Naive Bayes</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css" rel="stylesheet">
    <style>
        body {
            font-family: 'Inter', sans-serif;
            background-color: #f1f5f9;
            color: #1e293b;
        }
        .hero-header {
            background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 55%, #0ea5e9 100%);
            color: #ffffff;
            padding: 2.2rem 0 3.2rem;
            margin-bottom: -2.2rem;
        }
        .glass-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.06);
        }
        .profile-icon {
            width: 48px;
            height: 48px;
            border-radius: 12px;
            background: #eff6ff;
            color: #2563eb;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.5rem;
        }
        .quick-btn {
            font-size: 0.78rem;
            border-radius: 20px;
            padding: 0.25rem 0.75rem;
        }
        .result-box {
            border-radius: 14px;
            padding: 1.25rem;
            border: 1px solid transparent;
        }
        .result-positif { background: #ecfdf5; border-color: #a7f3d0; color: #065f46; }
        .result-negatif { background: #fef2f2; border-color: #fecaca; color: #991b1b; }
        .result-netral  { background: #fffbeb; border-color: #fde68a; color: #92400e; }
        .map-frame {
            border: 0;
            border-radius: 12px;
            width: 100%;
            height: 210px;
        }
        .progress {
            height: 10px;
            border-radius: 8px;
            background-color: #e2e8f0;
        }
    </style>
</head>
<body>

<!-- Hero Header -->
<header class="hero-header">
    <div class="container" style="max-width: 1080px;">
        <div class="d-flex flex-column flex-md-row justify-content-between align-items-md-center gap-2">
            <div>
                <span class="badge bg-white bg-opacity-25 text-white mb-2 px-3 py-1 rounded-pill">
                    <i class="bi bi-cpu me-1"></i> Sistem Informasi • Algoritma Naive Bayes
                </span>
                <h2 class="fw-bold mb-1">Analisis Sentimen Pelayanan SAMSAT Ungaran</h2>
                <p class="mb-0 text-white-50">Klasifikasi opini publik berdasarkan ulasan Google Maps menjadi Positif, Negatif, atau Netral.</p>
            </div>
            <div class="text-md-end">
                <a href="{{ maps_url }}" target="_blank" class="btn btn-light btn-sm fw-semibold rounded-pill px-3 shadow-sm">
                    <i class="bi bi-geo-alt-fill text-danger me-1"></i> Buka di Google Maps
                </a>
            </div>
        </div>
    </div>
</header>

<!-- Main Content -->
<main class="container pb-5" style="max-width: 1080px;">
    <div class="row g-4">

        <!-- Kolom Kiri: Profil SAMSAT Ungaran -->
        <div class="col-lg-4">
            <div class="glass-card p-4 h-100">
                <div class="d-flex align-items-center gap-3 mb-3">
                    <div class="profile-icon">
                        <i class="bi bi-building-check"></i>
                    </div>
                    <div>
                        <h6 class="fw-bold mb-0">SAMSAT Ungaran</h6>
                        <small class="text-muted">Kabupaten Semarang, Jawa Tengah</small>
                    </div>
                </div>
                <p class="small text-secondary mb-3">
                    Unit pelayanan publik satu atap untuk pengurusan pajak kendaraan bermotor (tahunan & 5 tahunan), ganti pelat nomor, mutasi, serta balik nama.
                </p>

                <!-- Mini Embed Google Maps -->
                <iframe
                    class="map-frame mb-3"
                    loading="lazy"
                    allowfullscreen
                    src="https://maps.google.com/maps?q=-7.1300719,110.4138157&hl=id&z=15&output=embed">
                </iframe>

                <div class="d-flex flex-column gap-2 small text-muted mb-3">
                    <div><i class="bi bi-pin-map text-primary me-2"></i>Koordinat: <code>-7.1300719, 110.4138157</code></div>
                    <div><i class="bi bi-database text-primary me-2"></i>Sumber Data: Ulasan Google Maps (150 data)</div>
                    <div><i class="bi bi-diagram-3 text-primary me-2"></i>Metode: Multinomial Naive Bayes</div>
                </div>

                <div class="alert alert-{{ status_type }} py-2 px-3 small mb-0 rounded-3">
                    <i class="bi bi-check-circle-fill me-1"></i> {{ status }}
                </div>
            </div>
        </div>

        <!-- Kolom Kanan: Uji Prediksi Sentimen -->
        <div class="col-lg-8">
            <div class="glass-card p-4 h-100">
                <div class="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-3">
                    <h5 class="fw-bold mb-0"><i class="bi bi-chat-square-text text-primary me-2"></i>Uji Prediksi Sentimen</h5>
                    <span class="badge bg-primary bg-opacity-10 text-primary rounded-pill px-3 py-1 small">1 Data Uji</span>
                </div>

                <form method="POST" action="/predict">
                    <div class="mb-2">
                        <label class="form-label small fw-semibold text-secondary">Masukkan Ulasan Pelayanan SAMSAT Ungaran:</label>
                        <textarea id="test_text" name="test_text" rows="4" class="form-control rounded-3" placeholder="Ketik atau tempel kalimat ulasan di sini..." required>{{ test_text or '' }}</textarea>
                    </div>

                    <!-- Tombol Contoh Cepat untuk Live Demo -->
                    <div class="d-flex flex-wrap align-items-center gap-2 mb-3">
                        <span class="small text-muted">Coba cepat:</span>
                        <button type="button" class="btn btn-outline-success quick-btn" onclick="isiContoh('Pelayanan cepat sekali, petugasnya ramah dan sangat informatif')">Positif</button>
                        <button type="button" class="btn btn-outline-danger quick-btn" onclick="isiContoh('Antreannya lama sekali dan sistem sering error tanpa kejelasan')">Negatif</button>
                        <button type="button" class="btn btn-outline-warning text-dark quick-btn" onclick="isiContoh('Mohon diperbaiki lagi alur informasi agar tidak terjadi salah paham')">Netral</button>
                    </div>

                    <button type="submit" class="btn btn-success fw-semibold px-4 rounded-3" {% if not ready %}disabled{% endif %}>
                        <i class="bi bi-magic me-1"></i> Analisis Sentimen Sekarang
                    </button>
                </form>

                <!-- Hasil Prediksi -->
                {% if prediction %}
                <div class="result-box result-{{ prediction }} mt-4">
                    <div class="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-3">
                        <div>
                            <div class="small text-uppercase fw-semibold opacity-75">Hasil Klasifikasi Naive Bayes</div>
                            <h3 class="fw-bold mb-0 text-uppercase">
                                {% if prediction == 'positif' %}<i class="bi bi-emoji-smile me-1"></i>
                                {% elif prediction == 'negatif' %}<i class="bi bi-emoji-frown me-1"></i>
                                {% else %}<i class="bi bi-emoji-neutral me-1"></i>{% endif %}
                                {{ prediction }}
                            </h3>
                        </div>
                        <span class="badge bg-white text-dark border px-3 py-2 rounded-pill">
                            Kepercayaan tertinggi: <strong>{{ top_prob }}%</strong>
                        </span>
                    </div>

                    <div class="bg-white rounded-3 p-3 border">
                        <div class="small fw-semibold text-secondary mb-2">Rincian Probabilitas per Kelas:</div>
                        {% for item in prob_list %}
                        <div class="mb-2">
                            <div class="d-flex justify-content-between small mb-1">
                                <span class="fw-medium">{{ item.label|capitalize }}</span>
                                <span class="fw-bold">{{ item.pct }}%</span>
                            </div>
                            <div class="progress">
                                <div class="progress-bar {% if item.label == 'positif' %}bg-success{% elif item.label == 'negatif' %}bg-danger{% else %}bg-warning{% endif %}"
                                     role="progressbar"
                                     style="width: {{ item.pct }}%;">
                                </div>
                            </div>
                        </div>
                        {% endfor %}
                    </div>
                </div>
                {% endif %}
            </div>
        </div>

    </div>
</main>

<script>
    function isiContoh(teks) {
        document.getElementById('test_text').value = teks;
    }
</script>
</body>
</html>
"""

def render_page(test_text="", prediction=None, prob_list=None, top_prob=None):
    return render_template_string(
        HTML_TEMPLATE,
        maps_url=SAMSAT_MAPS_URL,
        status=model_state["status"],
        status_type=model_state["status_type"],
        ready=(model_state["model"] is not None),
        test_text=test_text,
        prediction=prediction,
        prob_list=prob_list,
        top_prob=top_prob
    )

@app.route("/", methods=["GET"])
def index():
    return render_page()

@app.route("/predict", methods=["POST"])
def predict():
    test_text = request.form.get("test_text", "").strip()
    if not test_text or model_state["model"] is None:
        return render_page()

    cleaned = preprocess_text(test_text)
    vec = model_state["vectorizer"].transform([cleaned])
    pred = model_state["model"].predict(vec)[0]
    proba = model_state["model"].predict_proba(vec)[0]
    classes = model_state["model"].classes_

    prob_list = sorted(
        [{"label": c, "pct": round(float(p) * 100, 1)} for c, p in zip(classes, proba)],
        key=lambda x: x["pct"],
        reverse=True
    )
    top_prob = prob_list[0]["pct"] if prob_list else 0.0

    return render_page(test_text=test_text, prediction=pred, prob_list=prob_list, top_prob=top_prob)

if __name__ == "__main__":
    app.run(debug=True)