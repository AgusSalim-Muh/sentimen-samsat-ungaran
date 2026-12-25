import spaces
import os
import re
import joblib
import gradio as gr

MODEL_PATH = os.path.join("model", "model_nb.pkl")
VEC_PATH = os.path.join("model", "vectorizer.pkl")

SAMSAT_MAPS_URL = (
    "https://www.google.com/maps/place/SAMSAT+Ungaran/@-7.1300719,110.4112408,17z/"
    "data=!4m8!3m7!1s0x2e7088a56700d78b:0x45d3f92c23e66e8d!8m2!3d-7.1300719!4d110.4138157!9m1!1b1!16s%2Fg%2F11cjj7x8bk?entry=ttu"
)

# Muat model & vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)

def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@spaces.GPU(duration=5)
def prediksi_sentimen(teks: str):
    if not teks or not teks.strip():
        return "⚠️ Silakan masukkan kalimat ulasan terlebih dahulu.", {}

    bersih = preprocess_text(teks)
    vec = vectorizer.transform([bersih])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    classes = model.classes_

    # Dictionary probabilitas untuk komponen gr.Label (otomatis jadi bar persentase)
    skor = {c.capitalize(): float(p) for c, p in zip(classes, proba)}

    emoji = {"positif": "😊", "negatif": "😞", "netral": "😐"}.get(pred, "🔍")
    ringkasan = f"### {emoji} Hasil Prediksi: **{pred.upper()}**"
    return ringkasan, skor

custom_css = """
.gradio-container { max-width: 980px !important; margin: auto !important; }
"""

with gr.Blocks(title="Analisis Sentimen SAMSAT Ungaran", theme=gr.themes.Soft(), css=custom_css) as demo:
    gr.Markdown(
        f"""
        # 🏛️ Analisis Sentimen Pelayanan SAMSAT Ungaran
        Klasifikasi opini publik berdasarkan ulasan Google Maps menggunakan algoritma **Multinomial Naive Bayes** (`model_nb.pkl` + `vectorizer.pkl`).
        """
    )

    with gr.Row():
        # Kolom Kiri: Profil SAMSAT Ungaran & Google Maps
        with gr.Column(scale=1):
            gr.Markdown(
                f"""
                ### 📍 Profil Lokasi
                **SAMSAT Ungaran**  
                Kabupaten Semarang, Jawa Tengah

                Unit pelayanan publik satu atap untuk pengurusan pajak kendaraan bermotor (tahunan & 5 tahunan), ganti pelat nomor, mutasi, serta balik nama.

                - **Koordinat:** `-7.1300719, 110.4138157`
                - **Data Latih:** 150 ulasan Google Maps
                - **Metode:** Multinomial Naive Bayes

                [🔗 Buka Lokasi di Google Maps]({SAMSAT_MAPS_URL})
                """
            )
            gr.HTML(
                """
                <iframe
                    src="https://maps.google.com/maps?q=-7.1300719,110.4138157&hl=id&z=15&output=embed"
                    width="100%" height="200"
                    style="border:0; border-radius:12px;"
                    loading="lazy">
                </iframe>
                """
            )

        # Kolom Kanan: Input Ulasan & Output Prediksi
        with gr.Column(scale=2):
            input_teks = gr.Textbox(
                label="Masukkan Ulasan Pelayanan SAMSAT Ungaran",
                placeholder="Contoh: Pelayanan cepat sekali, petugasnya ramah dan informatif",
                lines=4,
            )
            btn_prediksi = gr.Button("🔍 Analisis Sentimen Sekarang", variant="primary")

            hasil_label = gr.Markdown()
            hasil_prob = gr.Label(num_top_classes=3, label="Rincian Probabilitas Naive Bayes")

            gr.Examples(
                examples=[
                    ["Pelayanan cepat sekali, petugasnya ramah dan sangat informatif"],
                    ["Antreannya lama sekali dan sistem sering error tanpa kejelasan"],
                    ["Mohon diperbaiki lagi alur informasi agar tidak terjadi salah paham"],
                ],
                inputs=input_teks,
                label="Contoh Ulasan Cepat (Klik untuk Coba)",
            )

    btn_prediksi.click(
        fn=prediksi_sentimen,
        inputs=input_teks,
        outputs=[hasil_label, hasil_prob],
    )

if __name__ == "__main__":
    demo.launch()