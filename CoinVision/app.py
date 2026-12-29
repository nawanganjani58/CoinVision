import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image

# =========================================================
# COINVISION - DETEKSI UANG KOIN
# =========================================================
st.set_page_config(
    page_title="CoinVision | Deteksi Uang Koin",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------- STYLE -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {
 background:radial-gradient(circle at 8% 0%,rgba(44,120,115,.18),transparent 27%),
 radial-gradient(circle at 95% 8%,rgba(226,169,75,.14),transparent 24%),#0b1220;
 color:#edf3f8;
}
.block-container {padding-top:1.5rem;padding-bottom:3rem;max-width:1450px;}
section[data-testid="stSidebar"] {background:linear-gradient(180deg,#111d2e,#0d1726);border-right:1px solid rgba(255,255,255,.08);}
.hero {padding:30px 34px;border:1px solid rgba(255,255,255,.11);border-radius:24px;
 background:linear-gradient(120deg,rgba(23,54,67,.96),rgba(18,31,49,.96));margin-bottom:24px;}
.eyebrow {color:#73d6c5;font-size:12px;font-weight:800;letter-spacing:2px;text-transform:uppercase;}
.hero h1 {font-family:'Space Grotesk',sans-serif;font-size:clamp(30px,4vw,46px);margin:8px 0 6px;color:#f6fbff;}
.hero p {color:#b7c8d8;margin:0;font-size:15px;}
.section-title {font-family:'Space Grotesk',sans-serif;font-size:21px;font-weight:700;margin:12px 0 14px;}
.panel {background:rgba(20,34,52,.88);border:1px solid rgba(255,255,255,.09);border-radius:20px;padding:20px;margin:8px 0 18px;}
.metric-card {background:linear-gradient(145deg,#17283b,#132033);border:1px solid rgba(255,255,255,.09);border-radius:18px;padding:18px 20px;min-height:110px;}
.metric-label {color:#9db0c2;font-size:12px;font-weight:700;letter-spacing:.7px;}
.metric-value {color:#f5f9fc;font-family:'Space Grotesk',sans-serif;font-size:27px;font-weight:700;margin-top:7px;}
.metric-note {color:#7fd6c7;font-size:12px;margin-top:2px;}
.info {background:rgba(47,119,112,.13);border:1px solid rgba(95,205,185,.28);border-radius:14px;padding:13px 16px;color:#c9e9e4;font-size:13px;}
.warning {background:rgba(209,151,56,.12);border:1px solid rgba(232,181,91,.3);border-radius:14px;padding:13px 16px;color:#f4d9a7;font-size:13px;}
div.stButton>button {border-radius:12px;border:0;font-weight:700;min-height:45px;background:linear-gradient(90deg,#48b6a6,#278c87);color:white;}
div.stDownloadButton>button {border-radius:12px;min-height:43px;font-weight:700;background:#20364b;color:#edf7ff;border:1px solid #38536b;}
div[data-testid="stFileUploader"] {border:1px dashed rgba(115,214,197,.55);border-radius:16px;padding:12px;background:rgba(22,44,58,.42);}
div[data-testid="stCameraInput"] {border:1px dashed rgba(115,214,197,.55);border-radius:16px;padding:12px;background:rgba(22,44,58,.42);}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ------------------------- HELPERS -------------------------
def image_to_bgr(uploaded_file):
    """Konversi hasil upload/kamera Streamlit menjadi format OpenCV."""
    pil_image = Image.open(uploaded_file).convert("RGB")
    rgb = np.array(pil_image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def bgr_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def rupiah(value):
    return "Rp " + f"{int(value):,}".replace(",", ".")

def detect_coins(image_bgr, min_area, max_area, min_circularity, blur_value,
                 reference_diameter_mm, reference_pixels,
                 denomination_diameters, tolerance_percent):
    """
    Deteksi bentuk koin berbasis kontur OpenCV.
    Nominal diperkirakan dari diameter setelah kalibrasi.
    Ini bukan model AI terlatih; hasil perlu diperiksa kembali.
    """
    output = image_bgr.copy()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur_value = int(blur_value)
    if blur_value % 2 == 0:
        blur_value += 1
    blurred = cv2.GaussianBlur(gray, (blur_value, blur_value), 0)
    edges = cv2.Canny(blurred, 45, 125)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    results = []
    scale = reference_pixels / reference_diameter_mm if reference_diameter_mm > 0 else None

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < min_circularity:
            continue

        (x, y), radius = cv2.minEnclosingCircle(contour)
        if radius < 5:
            continue

        diameter_px = radius * 2
        diameter_mm = diameter_px / scale if scale else None
        nominal = "Tidak diketahui"
        nominal_value = 0
        confidence = min(99.0, max(40.0, circularity * 100))

        if diameter_mm is not None:
            nearest_name, expected_mm = min(
                denomination_diameters.items(),
                key=lambda item: abs(item[1] - diameter_mm)
            )
            difference = abs(expected_mm - diameter_mm) / expected_mm * 100
            if difference <= tolerance_percent:
                nominal = nearest_name
                nominal_value = int(nearest_name.replace("Rp", "").replace(".", ""))
                confidence = max(40.0, min(99.0, 100 - difference * 2))
            else:
                confidence = max(20.0, 60 - difference)

        x1, y1 = int(x - radius), int(y - radius)
        x2, y2 = int(x + radius), int(y + radius)
        cv2.circle(output, (int(x), int(y)), int(radius), (70, 220, 185), 3)
        cv2.rectangle(output, (x1, y1), (x2, y2), (70, 220, 185), 2)
        label = f"{nominal} | {confidence:.0f}%"
        cv2.putText(output, label, (x1, max(22, y1 - 9)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        results.append({
            "Nomor": 0,
            "Nominal": nominal,
            "Nilai (Rp)": nominal_value,
            "Diameter (mm)": round(diameter_mm, 2) if diameter_mm is not None else None,
            "Confidence (%)": round(confidence, 1),
            "Circularity": round(circularity, 3)
        })

    results.sort(key=lambda item: (item["Nominal"], item["Diameter (mm)"] or 0))
    for index, item in enumerate(results, start=1):
        item["Nomor"] = index
    return output, results

# ------------------------- SIDEBAR -------------------------
with st.sidebar:
    st.markdown("## 🪙 CoinVision")
    st.caption("SMART COIN RECOGNITION")
    st.markdown("---")
    page = st.radio("NAVIGASI", ["🏠 Beranda", "🔎 Deteksi Koin", "📊 Panduan & Tentang"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**Status aplikasi**")
    st.markdown("🟢 Siap digunakan")
    st.caption("Computer Vision • OpenCV • Streamlit")
    st.markdown("---")
    st.caption("Project UAS — Pemrograman Berbasis Platform")

# ------------------------- HEADER -------------------------
st.markdown("""
<div class="hero">
 <div class="eyebrow">Computer Vision Application</div>
 <h1>🪙 CoinVision</h1>
 <p>Deteksi, perkirakan nominal, dan hitung uang koin melalui foto atau kamera perangkat.</p>
</div>
""", unsafe_allow_html=True)

# ------------------------- BERANDA -------------------------
if page == "🏠 Beranda":
    st.markdown('<div class="section-title">Selamat datang di CoinVision</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
      <h3 style="margin-top:0;color:#f3f8fc">Hitung koin lebih praktis.</h3>
      <p style="color:#b7c8d8">Pilih foto dari perangkat atau gunakan kamera laptop/HP secara langsung.
      Sistem akan mencari objek berbentuk lingkaran dan memperkirakan nominal berdasarkan kalibrasi ukuran.</p>
      <div class="info">Tips: letakkan koin terpisah di permukaan datar, gunakan pencahayaan terang, dan ambil foto dari arah atas.</div>
    </div>
    """, unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, number, heading, note in [
        (c1, "01", "Upload / Kamera", "Laptop dan HP"),
        (c2, "02", "Deteksi", "Kontur dan lingkaran"),
        (c3, "03", "Laporan", "Jumlah dan estimasi nilai")
    ]:
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{number} · COINVISION</div><div class="metric-value">{heading}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)
    if st.button("Mulai Deteksi Koin →", use_container_width=True):
        st.session_state["open_detector"] = True
        st.rerun()

# ------------------------- DETEKSI -------------------------
elif page == "🔎 Deteksi Koin":
    st.markdown('<div class="section-title">🔎 Area Deteksi Koin</div>', unsafe_allow_html=True)

    # Dua input tampil BERSAMAAN agar pengguna melihat upload dan kamera.
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("#### 1. Pilih cara memasukkan foto")
    st.markdown('<div class="info">Kamu bisa upload foto dari galeri/folder ATAU mengambil foto langsung dengan kamera. Gunakan salah satu input di bawah ini.</div>', unsafe_allow_html=True)
    upload_col, camera_col = st.columns(2, gap="large")
    with upload_col:
        st.markdown("### 📁 Upload foto")
        uploaded_file = st.file_uploader(
            "Pilih foto koin dari perangkat",
            type=["jpg", "jpeg", "png"],
            key="coin_upload"
        )
    with camera_col:
        st.markdown("### 📸 Foto langsung")
        camera_file = st.camera_input(
            "Buka kamera laptop atau HP",
            key="coin_camera",
            help="Izinkan akses kamera pada browser jika diminta."
        )
    st.markdown("</div>", unsafe_allow_html=True)

    # Pilih input yang baru/tersedia. Kamera diprioritaskan jika ada hasil foto.
    selected_file = camera_file if camera_file is not None else uploaded_file

    st.markdown('<div class="section-title">⚙️ Pengaturan deteksi</div>', unsafe_allow_html=True)
    setting_col, calibration_col = st.columns(2, gap="large")
    with setting_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Parameter gambar")
        min_area = st.slider("Luas kontur minimum", 100, 5000, 450, 50)
        max_area = st.slider("Luas kontur maksimum", 5000, 200000, 60000, 1000)
        circularity = st.slider("Batas kebulatan objek", 0.45, 0.95, 0.62, 0.01)
        blur = st.select_slider("Penghalusan gambar", options=[3, 5, 7, 9, 11, 13], value=7)
        st.markdown("</div>", unsafe_allow_html=True)

    with calibration_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Kalibrasi ukuran koin")
        st.caption("Ukur satu koin referensi pada foto. Masukkan diameter sebenarnya dan diameter pada gambar.")
        reference_diameter = st.number_input("Diameter koin referensi sebenarnya (mm)", 10.0, 40.0, 24.0, 0.5)
        reference_pixels = st.number_input("Diameter koin referensi pada gambar (piksel)", 10, 2000, 120, 1)
        denomination_diameters = {
            "Rp100": st.number_input("Diameter Rp100 (mm)", 10.0, 40.0, 23.0, 0.5),
            "Rp200": st.number_input("Diameter Rp200 (mm)", 10.0, 40.0, 25.0, 0.5),
            "Rp500": st.number_input("Diameter Rp500 (mm)", 10.0, 40.0, 27.0, 0.5),
            "Rp1.000": st.number_input("Diameter Rp1.000 (mm)", 10.0, 40.0, 24.0, 0.5)
        }
        tolerance = st.slider("Toleransi klasifikasi ukuran (%)", 3, 25, 12)
        st.markdown("</div>", unsafe_allow_html=True)

    if selected_file is not None:
        image_bgr = image_to_bgr(selected_file)
        st.markdown('<div class="section-title">🖼️ Preview foto</div>', unsafe_allow_html=True)
        st.image(bgr_to_rgb(image_bgr), use_container_width=True, caption="Foto yang akan diproses")

        if st.button("✨ Proses Deteksi Sekarang", use_container_width=True, type="primary"):
            with st.spinner("Menganalisis foto dan mencari koin..."):
                result_image, result_rows = detect_coins(
                    image_bgr, min_area, max_area, circularity, blur,
                    reference_diameter, reference_pixels,
                    denomination_diameters, tolerance
                )
            st.session_state["coin_result_image"] = result_image
            st.session_state["coin_result_rows"] = result_rows
            st.session_state["coin_result_ready"] = True

    else:
        st.markdown('<div class="info">Belum ada foto. Pilih file pada kotak Upload Foto atau tekan tombol kamera pada kotak Foto Langsung. Di HP, browser dapat menawarkan kamera belakang/depan sesuai perangkat.</div>', unsafe_allow_html=True)

    # Hasil tersimpan di session agar tetap tampil setelah rerun Streamlit.
    if st.session_state.get("coin_result_ready", False):
        rows = st.session_state.get("coin_result_rows", [])
        result_image = st.session_state.get("coin_result_image")
        st.markdown("---")
        st.markdown('<div class="section-title">📌 Hasil analisis</div>', unsafe_allow_html=True)
        if result_image is not None:
            st.image(bgr_to_rgb(result_image), caption="Hasil deteksi dengan bounding box dan label", use_container_width=True)

        df = pd.DataFrame(rows)
        total_coins = len(rows)
        recognized = [row for row in rows if row["Nominal"] != "Tidak diketahui"]
        unknown_count = total_coins - len(recognized)
        total_value = sum(row["Nilai (Rp)"] for row in recognized)

        metric_cols = st.columns(4)
        metric_data = [
            ("TOTAL OBJEK", str(total_coins), "Koin terdeteksi"),
            ("DIKENALI", str(len(recognized)), "Nominal terklasifikasi"),
            ("BELUM DIKENALI", str(unknown_count), "Perlu diperiksa"),
            ("ESTIMASI NILAI", rupiah(total_value), "Nominal dikenali")
        ]
        for col, item in zip(metric_cols, metric_data):
            with col:
                st.markdown(f'<div class="metric-card"><div class="metric-label">{item[0]}</div><div class="metric-value" style="font-size:22px">{item[1]}</div><div class="metric-note">{item[2]}</div></div>', unsafe_allow_html=True)

        st.markdown("#### Rincian setiap koin")
        if not df.empty:
            st.dataframe(df, use_container_width=True, hide_index=True)
            summary = df[df["Nominal"] != "Tidak diketahui"].groupby("Nominal", as_index=False).agg(
                Jumlah=("Nomor", "count"), Total=("Nilai (Rp)", "sum")
            )
            if not summary.empty:
                summary["Total"] = summary["Total"].apply(rupiah)
                st.markdown("#### Ringkasan per nominal")
                st.dataframe(summary, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Unduh laporan CSV",
                data=df.to_csv(index=False).encode("utf-8-sig"),
                file_name="laporan_deteksi_koin.csv",
                mime="text/csv"
            )
        else:
            st.warning("Belum ada objek koin terdeteksi. Coba foto lebih dekat, tambah pencahayaan, atau sesuaikan parameter.")
        st.markdown('<div class="warning">Catatan: confidence merupakan skor heuristik dari bentuk dan ukuran, bukan probabilitas model AI. Estimasi nominal bergantung pada kalibrasi dan ukuran koin yang kamu masukkan.</div>', unsafe_allow_html=True)

# ------------------------- PANDUAN -------------------------
else:
    st.markdown('<div class="section-title">📘 Panduan penggunaan</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
      <h4>Langkah penggunaan</h4>
      <ol style="color:#c1d0dc;line-height:1.9">
        <li>Buka menu Deteksi Koin.</li>
        <li>Pilih upload foto atau gunakan kamera langsung. Keduanya tersedia di layar yang sama.</li>
        <li>Jika memakai kamera, izinkan browser mengakses kamera perangkat.</li>
        <li>Masukkan ukuran referensi dan sesuaikan parameter deteksi.</li>
        <li>Tekan Proses Deteksi Sekarang.</li>
        <li>Lihat gambar dengan bounding box, label, confidence, jumlah, dan estimasi nilai.</li>
        <li>Unduh rincian hasil dalam format CSV.</li>
      </ol>
    </div>
    <div class="panel">
      <h4>Teknologi</h4>
      <ul style="color:#c1d0dc;line-height:1.9">
        <li>Python sebagai bahasa pemrograman.</li>
        <li>Streamlit untuk aplikasi web dan input kamera.</li>
        <li>OpenCV untuk pemrosesan gambar dan deteksi kontur.</li>
        <li>NumPy dan Pandas untuk pengolahan hasil.</li>
      </ul>
    </div>
    <div class="warning">
      <b>Catatan online:</b> setelah dipublikasikan, akses aplikasi melalui alamat HTTPS. Pengguna laptop maupun HP harus memberi izin kamera pada browser.
      Komponen kamera Streamlit menggunakan kamera perangkat yang membuka halaman. Browser HP dapat menyediakan pilihan kamera belakang/depan.
      Jika dibuka melalui alamat HTTP biasa dari perangkat lain, kamera dapat diblokir browser.
      Versi ini memakai deteksi kontur dan perkiraan diameter, bukan model deep learning terlatih.
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("<div style='text-align:center;color:#71879a;font-size:12px'>CoinVision · Aplikasi Deteksi Uang Koin · Python + Streamlit + OpenCV</div>", unsafe_allow_html=True)
