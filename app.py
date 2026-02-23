import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# --- SAYFA AYARLARI ---
st.set_page_config(
    page_title="Kullanici Segmentasyonu (Clustering)",
    page_icon="📊",
    layout="wide"
)

# --- GÜVENLİ IMPORT ---
TF_AVAILABLE = False
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    pass

st.title("📊 Kullanici Segmentasyonu (Clustering)")
st.markdown("---")

# --- MODEL YÜKLEME ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best_model.pkl')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best_model.pkl')

DL_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'dl_model.keras')
if not os.path.exists(DL_MODEL_PATH):
    DL_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'dl_model.keras')

DATA_PATH = os.path.join(BASE_DIR, 'userbehaviour.csv')
if not os.path.exists(DATA_PATH):
    DATA_PATH = os.path.join(BASE_DIR, 'data.csv')

DL_KMEANS_PATH = os.path.join(BASE_DIR, 'models', 'dl_kmeans.pkl')

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

@st.cache_resource
def load_dl_kmeans():
    if os.path.exists(DL_KMEANS_PATH):
        return joblib.load(DL_KMEANS_PATH)
    return None

@st.cache_resource
def load_dl_model():
    if TF_AVAILABLE and os.path.exists(DL_MODEL_PATH):
        try:
            return tf.keras.models.load_model(DL_MODEL_PATH)
        except Exception:
            return None
    return None

@st.cache_resource
def build_preprocessor():
    """Rebuild the preprocessing pipeline used in the notebook."""
    if os.path.exists(DATA_PATH):
        data = pd.read_csv(DATA_PATH, encoding='latin1', low_memory=False)
        data.columns = data.columns.str.lower().str.replace(' ', '_').str.replace(r'[^a-z0-9_]', '', regex=True)
        if 'userid' in data.columns:
            data.drop('userid', axis=1, inplace=True)
        data = pd.get_dummies(data, drop_first=True)
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        pipeline.fit(data)
        return pipeline, list(data.columns)
    return None, None

model = load_model()
dl_model = load_dl_model()
dl_kmeans = load_dl_kmeans()
preprocessor, expected_cols = build_preprocessor()

# --- SIDEBAR ---
st.sidebar.header("👤 Kullanici Profili")

def user_input_features():
    screen_time = st.sidebar.slider("Ortalama Ekran Süresi", 0.0, 50.0, 25.0)
    spend = st.sidebar.number_input("Uygulamada Harcanan (INR)", 0.0, 1000.0, 100.0)
    ratings = st.sidebar.slider("Puan (Rating)", 0, 10, 5)
    left_review = st.sidebar.selectbox("Yorum Yapti mi?", [0, 1], format_func=lambda x: "Evet" if x == 1 else "Hayir")
    new_password = st.sidebar.number_input("Sifre Yenileme Istegi", 0, 20, 0)
    last_visited = st.sidebar.number_input("Son Ziyaret (Dakika)", 0, 50000, 100)
    status = st.sidebar.selectbox("Durum", ["Installed", "Uninstalled"])

    data = {
        'average_screen_time': screen_time,
        'average_spent_on_app_inr': spend,
        'ratings': ratings,
        'new_password_request': new_password,
        'last_visited_minutes': last_visited,
        'left_review': left_review,
        'status': status
    }
    return pd.DataFrame([data])

input_df = user_input_features()

st.subheader("🧐 Incelenen Kullanici")
st.dataframe(input_df)

def preprocess_input(df_input, expected_columns):
    """Apply the same preprocessing as the notebook: get_dummies then scale."""
    df_proc = df_input.copy()
    df_proc = pd.get_dummies(df_proc, drop_first=True)
    # Align columns with training data
    for col in expected_columns:
        if col not in df_proc.columns:
            df_proc[col] = 0
    df_proc = df_proc[expected_columns]
    return df_proc

# --- Cluster descriptions based on notebook analysis (Updated to 4 clusters) ---
cluster_descriptions = {
    0: "Bu küme genellikle orta düzey ekran süresi ve harcama yapan aktif kullanicilardir.",
    1: "Bu küme düsük ekran süresi ve düsük harcama ile pasif kullanicilardir.",
    2: "Bu küme yüksek ekran süresi ve yüksek harcama yapan sadik kullanicilardir.",
    3: "Bu küme değişken davranış gösteren veya yeni tanımlanan kullanıcı grubudur.",
}

if st.button("🚀 Segmenti Belirle"):
    if model is None:
        st.error("Model dosyasi bulunamadi!")
    elif preprocessor is None:
        st.error("Veri dosyasi bulunamadi! Preprocessing yapilamadi.")
    else:
        try:
            # Preprocess: get_dummies + align columns
            df_processed = preprocess_input(input_df, expected_cols)
            # Scale using the fitted pipeline
            X_scaled = preprocessor.transform(df_processed)

            st.markdown("---")
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("🤖 ML Sonucu (KMeans)")
                cluster = model.predict(X_scaled)[0]
                st.success(f"**Kullanici Kümesi: {cluster}**")
                desc = cluster_descriptions.get(cluster, "Bu küme hakkinda detayli analiz yapilmalidir.")
                st.caption(f"💡 {desc}")

            with col2:
                st.subheader("🧠 DL Sonucu (Autoencoder + KMeans)")
                if dl_model is not None:
                    try:
                        # The notebook trained the Autoencoder with 8 features
                        X_scaled_dl = np.hstack([X_scaled, [[cluster]]])
                        embeddings = dl_model.predict(X_scaled_dl, verbose=0)
                        
                        if dl_kmeans is not None:
                            dl_cluster_id = dl_kmeans.predict(embeddings)[0]
                            st.info(f"**Kullanici Kümesi: {dl_cluster_id}**")
                            desc_dl = cluster_descriptions.get(dl_cluster_id, "Bu küme hakkinda detayli analiz yapilmalidir.")
                            st.caption(f"💡 {desc_dl}")
                        else:
                            st.warning("DL-KMeans modeli (.pkl) yüklenemedi.")
                            st.write("Embeddings:", embeddings)
                    except Exception as e_dl:
                        st.error(f"DL Özellik çıkarımı hatası: {e_dl}")
                else:
                    st.warning("DL Modeli (.keras) bulunamadi.")

        except Exception as e:
            st.error("Hata: " + str(e))
