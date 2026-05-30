import os
import base64
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image


st.set_page_config(
    page_title="Wisata Lens",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0d1f15; color: #f0ead6; }
.block-container { padding: 0 2rem 3rem !important; max-width: 1200px !important; }

/* Hero */
.hero {
    position: relative; width: 100%; min-height: 210px;
    background: linear-gradient(135deg, #0d3320 0%, #145a32 40%, #1e7a45 70%, #0d3320 100%);
    border-radius: 0 0 32px 32px; margin-bottom: 2.5rem; overflow: hidden;
    display: flex; flex-direction: column; align-items: center;
    justify-content: center; padding: 2.5rem 1rem 2rem; text-align: center;
}
.hero::before {
    content: ''; position: absolute; inset: 0;
    background-image:
        radial-gradient(ellipse at 20% 50%, rgba(212,175,55,.12) 0%, transparent 60%),
        radial-gradient(ellipse at 80% 30%, rgba(30,200,100,.08) 0%, transparent 50%);
}
.hero-deco { position:absolute; font-size:110px; opacity:.06; pointer-events:none; user-select:none; }
.hero-deco-1 { top:-10px; left:-10px; transform:rotate(-20deg); }
.hero-deco-2 { bottom:-20px; right:20px; transform:rotate(15deg); }
.hero-badge {
    display:inline-block; background:rgba(212,175,55,.18);
    border:1px solid rgba(212,175,55,.4); color:#d4af37;
    font-size:11px; font-weight:500; letter-spacing:.12em;
    text-transform:uppercase; padding:4px 14px; border-radius:20px; margin-bottom:14px;
}
.hero-title {
    font-family:'Playfair Display',serif; font-size:clamp(2rem,5vw,3.2rem);
    font-weight:900; color:#f5f0e8; line-height:1.1; margin:0 0 10px; letter-spacing:-.02em;
}
.hero-title span { color:#d4af37; }
.hero-sub { font-size:14px; color:rgba(240,234,214,.65); font-weight:300; max-width:500px; line-height:1.6; }

/* Section title */
.section-title {
    font-family:'Playfair Display',serif; font-size:1.5rem; font-weight:700;
    color:#f5f0e8; margin:2rem 0 1rem; display:flex; align-items:center; gap:10px;
}
.section-title::after {
    content:''; flex:1; height:1px;
    background:linear-gradient(90deg,rgba(212,175,55,.4),transparent); margin-left:8px;
}

/* Result card */
.result-card {
    background:linear-gradient(160deg,#0f2a1a 0%,#112416 100%);
    border:1px solid rgba(212,175,55,.2); border-radius:18px; overflow:hidden;
    transition:transform .2s,border-color .2s,box-shadow .2s; height:100%;
}
.result-card:hover {
    transform:translateY(-4px); border-color:rgba(212,175,55,.55);
    box-shadow:0 12px 32px rgba(0,0,0,.4);
}
.result-card-img { width:100%; height:200px; object-fit:cover; display:block; }
.result-card-body { padding:14px 16px 18px; }
.rank-pill {
    display:inline-flex; align-items:center; gap:5px;
    background:rgba(212,175,55,.15); border:1px solid rgba(212,175,55,.35);
    color:#d4af37; font-size:11px; font-weight:600; letter-spacing:.08em;
    padding:3px 10px; border-radius:20px; margin-bottom:8px;
}
.result-name { font-family:'Playfair Display',serif; font-size:1.15rem; font-weight:700; color:#f5f0e8; margin-bottom:4px; }
.sim-row { display:flex; align-items:center; gap:8px; margin-bottom:12px; }
.sim-label { font-size:11px; color:rgba(240,234,214,.5); }
.sim-val   { font-size:13px; font-weight:600; }
.sim-track { flex:1; height:5px; background:rgba(255,255,255,.08); border-radius:3px; overflow:hidden; }
.meta-grid { display:grid; grid-template-columns:1fr 1fr; gap:6px 10px; margin-top:10px; }
.meta-item { font-size:11.5px; color:rgba(240,234,214,.6); line-height:1.5; }
.meta-item strong { color:#f0ead6; font-weight:500; display:block; font-size:10px; text-transform:uppercase; letter-spacing:.06em; }
.meta-desc { font-size:12px; color:rgba(240,234,214,.55); line-height:1.65; margin-top:8px; padding-top:8px; border-top:1px solid rgba(255,255,255,.07); }
.tipe-chip  { display:inline-block; font-size:10.5px; padding:2px 8px; border-radius:8px; font-weight:500; margin-bottom:6px; }
.chip-gunung { background:rgba(250,200,50,.13); color:#fbc832; }
.chip-pantai { background:rgba(56,189,248,.13); color:#38bdf8; }

/* Query box */
.query-box { background:rgba(255,255,255,.03); border:1px solid rgba(212,175,55,.2); border-radius:16px; padding:14px; text-align:center; }
.query-label { font-size:11px; text-transform:uppercase; letter-spacing:.1em; color:rgba(240,234,214,.45); margin-bottom:8px; }

/* Sidebar */
section[data-testid="stSidebar"] { background:#0a1a10 !important; border-right:1px solid rgba(212,175,55,.12); }
section[data-testid="stSidebar"] * { color:#f0ead6 !important; }
.sidebar-logo { font-family:'Playfair Display',serif; font-size:1.4rem; font-weight:700; color:#d4af37 !important; margin-bottom:4px; }
.sidebar-divider { height:1px; background:linear-gradient(90deg,rgba(212,175,55,.3),transparent); margin:12px 0; }

/* Streamlit overrides */
div[data-testid="stFileUploader"] { background:rgba(255,255,255,.03) !important; border-radius:12px; border:1.5px dashed rgba(212,175,55,.3) !important; }
.stButton > button { background:linear-gradient(135deg,#1e7a45,#145a32) !important; color:#f5f0e8 !important; border:1px solid rgba(212,175,55,.3) !important; border-radius:10px !important; font-family:'DM Sans',sans-serif !important; font-weight:500 !important; }
.stButton > button:hover { background:linear-gradient(135deg,#25a356,#1e7a45) !important; border-color:rgba(212,175,55,.6) !important; transform:translateY(-1px) !important; }
.stSpinner > div { border-top-color:#d4af37 !important; }

/* Map */
.map-card { background:linear-gradient(160deg,#0f2a1a,#112416); border:1px solid rgba(212,175,55,.2); border-radius:18px; padding:20px; margin-top:1.5rem; }
.map-title { font-family:'Playfair Display',serif; font-size:1.1rem; color:#d4af37; margin-bottom:12px; }

/* Stat card */
.stat-card { background:rgba(255,255,255,.04); border:1px solid rgba(212,175,55,.12); border-radius:12px; padding:14px 16px; text-align:center; margin-bottom:8px; }
.stat-num { font-family:'Playfair Display',serif; font-size:1.8rem; color:#d4af37; font-weight:700; line-height:1; }
.stat-lbl { font-size:11px; color:rgba(240,234,214,.5); margin-top:4px; }

/* How it works */
.how-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-top:.5rem; }
.how-card { background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.07); border-radius:14px; padding:16px; text-align:center; }
.how-icon { font-size:28px; margin-bottom:8px; }
.how-title { font-size:12px; font-weight:600; color:#d4af37; margin-bottom:4px; text-transform:uppercase; letter-spacing:.06em; }
.how-desc  { font-size:11.5px; color:rgba(240,234,214,.5); line-height:1.5; }

/* Footer */
.footer { text-align:center; padding:2rem 0 1rem; color:rgba(240,234,214,.25); font-size:11px; border-top:1px solid rgba(255,255,255,.05); margin-top:3rem; }
</style>
""", unsafe_allow_html=True)



KELAS = ['gunung_bromo', 'gunung_rinjani', 'pantai_pandawa', 'pantai_kuta']
KELAS_DISPLAY = {
    'gunung_bromo':   'Gunung Bromo',
    'gunung_rinjani': 'Gunung Rinjani',
    'pantai_pandawa': 'Pantai Pandawa',
    'pantai_kuta':    'Pantai Kuta',
}
KELAS_ICON = {
    'gunung_bromo':   '🌋',
    'gunung_rinjani': '⛰️',
    'pantai_pandawa': '🏖️',
    'pantai_kuta':    '🌊',
}
GPS = {
    'gunung_bromo':   {'lat': -7.9425,  'lon': 112.9530},
    'gunung_rinjani': {'lat': -8.4120,  'lon': 116.4650},
    'pantai_pandawa': {'lat': -8.8481,  'lon': 115.1694},
    'pantai_kuta':    {'lat': -8.7184,  'lon': 115.1686},
}
METADATA_CSV  = 'metadata/wisata_metadata.csv'
MODEL_PATH    = 'models/mobilenetv2_wisata.h5'
FEATURES_PATH = 'features/features.npy'
LABELS_PATH   = 'features/labels.npy'
FILENAMES_PATH= 'features/filenames.npy'


# ─────────────────────────────────────────────────────────────
# LOAD DATA 
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Memuat model AI…")
def load_extractor():
    """Load MobileNetV2 dan buat feature extractor (output layer GAP)."""
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras import Model
    full  = load_model(MODEL_PATH)
    extr  = Model(inputs=full.input,
                  outputs=full.get_layer('gap_features').output,
                  name='FeatureExtractor')
    return extr


@st.cache_data(show_spinner="Memuat database fitur…")
def load_database():
    """Load feature database hasil ekstraksi dari Colab."""
    feat  = np.load(FEATURES_PATH)    # (1400, 1280)
    labs  = np.load(LABELS_PATH)      # (1400,)
    fnames= np.load(FILENAMES_PATH)   # (1400,)
    return feat, labs, fnames


@st.cache_data(show_spinner="Memuat metadata…")
def load_metadata() -> pd.DataFrame:
    """
    Load metadata dari CSV yang dibuat di Colab.
    Satu baris per gambar, tapi untuk tampilan kita ambil
    1 baris representatif per kelas (baris pertama tiap kelas).
    """
    df = pd.read_csv(METADATA_CSV, encoding='utf-8')
    return df


def get_meta_for_class(df: pd.DataFrame, kelas_key: str) -> dict:
    """Ambil satu baris metadata (dict) untuk kelas tertentu."""
    rows = df[df['kelas'] == kelas_key]
    if len(rows) == 0:
        return {}
    return rows.iloc[0].to_dict()


# ─────────────────────────────────────────────────────────────
# FUNGSI BANTU
# ─────────────────────────────────────────────────────────────
def preprocess(pil_img):
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    img = pil_img.convert('RGB').resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    return preprocess_input(np.expand_dims(arr, axis=0))


def search_top3(pil_img, extractor, db_feat, db_labels, db_filenames):
    """
    Cosine Similarity: sim(A,B) = (A·B) / (||A|| × ||B||)
    Nilai mendekati 1.0 = sangat mirip.
    """
    from sklearn.metrics.pairwise import cosine_similarity
    q_feat = extractor.predict(preprocess(pil_img), verbose=0)  # (1, 1280)
    sims   = cosine_similarity(q_feat, db_feat)[0]               # (1400,)
    top3   = np.argsort(sims)[::-1][:3]
    results = []
    for rank, idx in enumerate(top3, 1):
        kk = KELAS[int(db_labels[idx])]
        results.append({
            'rank':      rank,
            'kelas_key': kk,
            'nama':      KELAS_DISPLAY[kk],
            'icon':      KELAS_ICON[kk],
            'sim':       float(sims[idx]),
            'sim_pct':   f"{sims[idx]*100:.1f}%",
            'filepath':  os.path.join('dataset', str(db_filenames[idx])),
            'gps':       GPS[kk],
        })
    return results, sims


def img_to_b64(path: str) -> str | None:
    """Konversi file gambar ke base64 string untuk embed di HTML."""
    if not os.path.exists(path):
        return None
    ext  = path.split('.')[-1].lower()
    mime = 'image/jpeg' if ext in ('jpg', 'jpeg') else 'image/png'
    with open(path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:{mime};base64,{b64}"


def get_sample_path(kelas_key: str) -> str | None:
    """Ambil gambar contoh — skip kalau folder dataset tidak ada."""
    folder = os.path.join('dataset', kelas_key)
    if not os.path.exists(folder):
        return None  
    files = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])
    return os.path.join(folder, files[0]) if files else None

def sim_color(sim: float) -> str:
    if sim >= 0.85: return '#4ade80'
    if sim >= 0.70: return '#fbbf24'
    return '#f87171'


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🌴 Wisata Lens</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:11px;color:rgba(240,234,214,.4);margin-bottom:8px;">Informatika Pariwisata</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

    st.markdown("**⚙️ Pengaturan**")
    show_cosine = st.toggle("Penjelasan Cosine Similarity", value=False)
    show_debug  = st.toggle("Tampilkan skor debug", value=False)

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    st.markdown("**📊 Statistik Model**")
    for val, lbl in [("1.400","Total gambar"),("4","Kelas destinasi"),("82.5%","Val accuracy"),("1.280","Dimensi fitur")]:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{val}</div><div class="stat-lbl">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    st.markdown("**🗺️ Destinasi tersedia**")
    for k in KELAS:
        st.markdown(f"{KELAS_ICON[k]} {KELAS_DISPLAY[k]}")

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:11px;color:rgba(240,234,214,.3);line-height:1.8;">
    Model: MobileNetV2<br>Transfer learning: ImageNet<br>
    Similarity: Cosine Similarity<br>Framework: TensorFlow / Keras
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <span class="hero-deco hero-deco-1">🌋</span>
    <span class="hero-deco hero-deco-2">🌴</span>
    <div class="hero-badge">Informatika Pariwisata · AI Image Recognition</div>
    <h1 class="hero-title">Wisata <span>Lens</span></h1>
    <p class="hero-sub">Unggah foto destinasi wisata Indonesia dan biarkan kecerdasan buatan mengenali lokasi beserta informasi lengkapnya.</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# LOAD SEMUA RESOURCE
# ─────────────────────────────────────────────────────────────
model_ready = False
meta_df     = None
try:
    extractor              = load_extractor()
    db_feat, db_labs, db_fn = load_database()
    meta_df                = load_metadata()
    model_ready            = True
except Exception as e:
    st.error(f"⚠️ Gagal memuat resource: {e}")
    st.info("Pastikan tersedia:\n- `models/mobilenetv2_wisata.h5`\n- `features/features.npy`, `labels.npy`, `filenames.npy`\n- `metadata/wisata_metadata.csv`")


# ─────────────────────────────────────────────────────────────
# CARA KERJA
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="how-grid">
  <div class="how-card"><div class="how-icon">📸</div><div class="how-title">Upload Foto</div><div class="how-desc">Unggah gambar destinasi wisata JPG atau PNG</div></div>
  <div class="how-card"><div class="how-icon">🧠</div><div class="how-title">Ekstraksi Fitur</div><div class="how-desc">MobileNetV2 mengubah gambar menjadi vektor 1.280 dimensi</div></div>
  <div class="how-card"><div class="how-icon">🔍</div><div class="how-title">Cosine Similarity</div><div class="how-desc">Dibandingkan dengan 1.400 gambar database, tampil Top-3 terdekat</div></div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# UPLOAD + CONTOH GAMBAR
# ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📤 Unggah Gambar</div>', unsafe_allow_html=True)

col_up, col_sample = st.columns([3, 2], gap="large")
with col_up:
    uploaded = st.file_uploader(
        "Pilih gambar wisata (JPG / JPEG / PNG)",
        type=['jpg', 'jpeg', 'png'],
    )
analisis_clicked = False
if uploaded is not None:
    # Preview gambar yang diupload
    prev_col, btn_col = st.columns([1, 1], gap="large")
    with prev_col:
        st.markdown('<div class="query-box">', unsafe_allow_html=True)
        st.markdown('<div class="query-label">Gambar yang diunggah</div>', unsafe_allow_html=True)
        query_pil = Image.open(uploaded)
        st.image(query_pil, use_column_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with btn_col:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("""
        <div style="color:rgba(240,234,214,.6);font-size:13px;margin-bottom:16px;line-height:1.7;">
        Gambar berhasil diunggah.<br>
        Klik tombol di bawah untuk memulai analisis dengan AI.
        </div>
        """, unsafe_allow_html=True)
        analisis_clicked = st.button("🔍 Analisis Gambar", type="primary")
else:
    query_pil = None
    st.markdown("""
    <div style="text-align:center;padding:2.5rem 1rem;color:rgba(240,234,214,.3);font-size:14px;line-height:2;">
        <div style="font-size:48px;margin-bottom:12px;">🏝️</div>
        Unggah foto wisata di atas untuk memulai deteksi<br>
        <span style="font-size:12px;">Mendukung: Gunung Bromo · Gunung Rinjani · Pantai Pandawa · Pantai Kuta</span>
    </div>
    """, unsafe_allow_html=True)
 
# ─────────────────────────────────────────────────────────────
# HASIL DETEKSI
# ─────────────────────────────────────────────────────────────
if query_pil and model_ready:

    # Gambar query
    st.markdown('<div class="section-title">🖼️ Gambar Query</div>', unsafe_allow_html=True)
    qc, _ = st.columns([1, 2])
    with qc:
        st.markdown('<div class="query-box">', unsafe_allow_html=True)
        st.markdown(f'<div class="query-label">{query_label}</div>', unsafe_allow_html=True)
        st.image(query_pil, use_column_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Inferensi
    with st.spinner("🔍 Menganalisis gambar…"):
        results, all_sims = search_top3(query_pil, extractor, db_feat, db_labs, db_fn)

    # ── Top-3 cards ──────────────────────────────────────────
    st.markdown('<div class="section-title">🏆 Top 3 Destinasi Terdekat</div>', unsafe_allow_html=True)

    rank_labels = ["🥇 Hasil Terbaik", "🥈 Hasil Ke-2", "🥉 Hasil Ke-3"]
    cols = st.columns(3, gap="medium")

    for col, res in zip(cols, results):
        meta = get_meta_for_class(meta_df, res['kelas_key']) if meta_df is not None else {}
        sc_  = sim_color(res['sim'])
        tipe = meta.get('tipe', '')
        tipe_cls = 'chip-gunung' if 'gunung' in res['kelas_key'] else 'chip-pantai'

        # Gambar representatif
        sp   = get_sample_path(res['kelas_key'])
        b64  = img_to_b64(sp) if sp else None
        img_tag = f'<img class="result-card-img" src="{b64}" alt="{res["nama"]}">' if b64 else \
                  f'<div class="result-card-img" style="background:#0d2e1a;display:flex;align-items:center;justify-content:center;font-size:48px;">{res["icon"]}</div>'

        # Ambil kolom metadata dari CSV (nama kolom sesuai kode Colab kamu)
        def m(key, fallback='-'):
            return str(meta.get(key, fallback)) if meta else fallback

        with col:
            st.markdown(f"""
            <div class="result-card">
                {img_tag}
                <div class="result-card-body">
                    <div class="rank-pill">{rank_labels[res['rank']-1]}</div>
                    <span class="tipe-chip {tipe_cls}">{tipe}</span>
                    <div class="result-name">{res['icon']} {res['nama']}</div>

                    <div class="sim-row">
                        <span class="sim-label">Similarity</span>
                        <div class="sim-track">
                            <div style="width:{res['sim']*100:.1f}%;height:100%;
                                        background:{sc_};border-radius:3px;"></div>
                        </div>
                        <span class="sim-val" style="color:{sc_};">{res['sim_pct']}</span>
                    </div>

                    <div class="meta-grid">
                        <div class="meta-item">
                            <strong>📍 Provinsi</strong>{m('provinsi')}
                        </div>
                        <div class="meta-item">
                            <strong>🏔️ Ketinggian</strong>{m('ketinggian')}
                        </div>
                        <div class="meta-item">
                            <strong>🎟️ Tiket</strong>{m('tiket')}
                        </div>
                        <div class="meta-item">
                            <strong>📅 Waktu Terbaik</strong>{m('waktu_terbaik')}
                        </div>
                    </div>

                    <div class="meta-desc">{m('deskripsi')}</div>

                    <div style="margin-top:10px;padding-top:8px;
                                border-top:1px solid rgba(255,255,255,.07);
                                font-size:11px;color:rgba(240,234,214,.45);">
                        <strong style="color:rgba(240,234,214,.6);font-size:10px;
                                       text-transform:uppercase;letter-spacing:.06em;">
                            Daya Tarik
                        </strong><br>{m('daya_tarik')}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Debug ─────────────────────────────────────────────────
    if show_debug:
        st.markdown("**Debug — raw similarity scores:**")
        for r in results:
            st.code(f"#{r['rank']} {r['nama']}: {r['sim']:.6f}")

    # ── Penjelasan cosine ──────────────────────────────────────
    if show_cosine:
        st.markdown('<div class="section-title">📐 Cara Kerja Cosine Similarity</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="background:rgba(255,255,255,.03);border:1px solid rgba(212,175,55,.15);
                    border-radius:14px;padding:20px;font-size:13px;line-height:1.8;
                    color:rgba(240,234,214,.7);">
            <p>Setelah MobileNetV2 mengubah gambar menjadi vektor <b>1.280 dimensi</b>,
            <b style="color:#d4af37;">Cosine Similarity</b> mengukur <i>sudut</i> antara dua vektor:</p>
            <pre style="background:rgba(0,0,0,.3);padding:10px;border-radius:8px;color:#4ade80;">
cos(A, B) = (A · B) / (||A|| × ||B||)</pre>
            <p>Nilai <b>1.0</b> = identik &nbsp;|&nbsp; Nilai <b>0.0</b> = tidak mirip.<br>
            Dipilih karena tidak terpengaruh panjang/magnitude vektor — hanya orientasi
            yang diperhitungkan, ideal untuk fitur gambar high-dimensional.</p>
        </div>
        """, unsafe_allow_html=True)

    # ── PETA GPS ──────────────────────────────────────────────
    st.markdown('<div class="section-title">🗺️ Lokasi Destinasi di Peta</div>', unsafe_allow_html=True)
    st.markdown('<div class="map-card">', unsafe_allow_html=True)
    st.markdown('<div class="map-title">📍 Koordinat GPS Top-3 Destinasi</div>', unsafe_allow_html=True)

    map_df = pd.DataFrame([
        {'lat': r['gps']['lat'], 'lon': r['gps']['lon'],
         'nama': r['nama'], 'rank': r['rank']}
        for r in results
    ])
    st.map(map_df, latitude='lat', longitude='lon', zoom=5, use_container_width=True)

    # Info koordinat
    ic1, ic2, ic3 = st.columns(3)
    for col, res in zip([ic1, ic2, ic3], results):
        with col:
            st.markdown(f"""
            <div style="background:rgba(255,255,255,.04);border-radius:10px;
                        padding:10px 12px;text-align:center;font-size:12px;margin-top:8px;">
                <div style="font-size:20px;margin-bottom:4px;">{res['icon']}</div>
                <div style="font-weight:600;color:#f0ead6;margin-bottom:2px;">{res['nama']}</div>
                <div style="color:rgba(240,234,214,.4);font-size:11px;">
                    {res['gps']['lat']}, {res['gps']['lon']}
                </div>
                <div style="color:#d4af37;font-size:11px;margin-top:3px;">
                    Rank #{res['rank']} · {res['sim_pct']}
                </div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Placeholder
elif not query_pil:
    st.markdown("""
    <div style="text-align:center;padding:3rem 1rem;color:rgba(240,234,214,.3);font-size:14px;line-height:2;">
        <div style="font-size:48px;margin-bottom:12px;">🏝️</div>
        Unggah foto wisata di atas untuk memulai deteksi<br>
        <span style="font-size:12px;">Mendukung: Gunung Bromo · Gunung Rinjani · Pantai Pandawa · Pantai Kuta</span>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Wisata Lens · Informatika Pariwisata ·
    MobileNetV2 + Cosine Similarity ·
    Dataset 1.400 gambar · 4 Destinasi Wisata Indonesia
</div>
""", unsafe_allow_html=True)
