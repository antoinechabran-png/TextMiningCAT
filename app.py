import streamlit as st
import pandas as pd
import requests
import os
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Language Engines
import jieba
from pythainlp import word_tokenize as thai_tokenize
import arabic_reshaper
from bidi.algorithm import get_display

# --- CONFIGURATION & FONT ENGINE ---
FONT_URLS = {
    "Chinese": "https://github.com/googlefonts/noto-cjk/raw/main/Sans/SubsetOTF/SC/NotoSansSC-Regular.otf",
    "Thai": "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/NotoSansThai/NotoSansThai-Regular.ttf",
    "Arabic": "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/NotoSansArabic/NotoSansArabic-Regular.ttf"
}

@st.cache_data(show_spinner="Updating Language Engine...")
def download_font(lang):
    url = FONT_URLS.get(lang)
    font_filename = f"noto_{lang.lower()}.ttf"
    if not os.path.exists(font_filename):
        response = requests.get(url)
        with open(font_filename, "wb") as f:
            f.write(response.content)
    fe = fm.FontEntry(fname=font_filename, name=f'Noto{lang}')
    fm.fontManager.ttflist.insert(0, fe)
    plt.rcParams['font.family'] = fe.name
    return font_filename

def process_text(text, lang, stops):
    if not text or pd.isna(text): return ""
    text = str(text).strip()
    if lang == "Chinese":
        tokens = jieba.lcut(text)
        return " ".join([t for t in tokens if t not in stops and len(t) > 1])
    elif lang == "Thai":
        tokens = thai_tokenize(text, engine="newmm")
        return " ".join([t for t in tokens if t not in stops and len(t) > 1])
    elif lang == "Arabic":
        import re
        words = re.findall(r'[\u0600-\u06FF]+', text)
        reshaped = [arabic_reshaper.reshape(w) for w in words if w not in stops]
        return " ".join([get_display(w) for w in reshaped])
    return text

def make_cloud(text, font_p, color):
    return WordCloud(
        font_path=font_p,
        background_color="white",
        width=800, height=500,
        colormap=color,
        collocations=False
    ).generate(text)

# --- UI SETUP ---
st.set_page_config(page_title="Eastern Lab Pro", layout="wide")
st.title("🧪 Fragrance Lab: Eastern Pro Edition")

with st.sidebar:
    st.header("⚙️ Core Settings")
    lang_choice = st.selectbox("Language Mode", ["Chinese", "Thai", "Arabic"])
    palette_choice = st.selectbox("Color Theme", ["viridis", "plasma", "inferno", "magma", "copper", "RdPu"])
    
    uploaded_file = st.file_uploader("Upload Verbatim Data", type=["xlsx"])
    
    st.divider()
    user_stops = st.text_area("Exclusions (comma separated)", "")
    stop_list = [s.strip() for s in user_stops.split(",") if s.strip()]

if uploaded_file:
    font_path = download_font(lang_choice)
    df_raw = pd.read_excel(uploaded_file)
    
    # Selection of columns
    v_col = st.sidebar.selectbox("Verbatim Column", df_raw.columns)
    p_col = st.sidebar.selectbox("Product ID Column", df_raw.columns)
    g_col = st.sidebar.selectbox("Group Filter Column (Optional)", ["None"] + list(df_raw.columns))

    # Apply Group Filter
    df_final = df_raw.copy()
    if g_col != "None":
        groups = sorted(df_raw[g_col].dropna().unique())
        selected_groups = st.sidebar.multiselect("Select Group Codes", groups)
        if selected_groups:
            df_final = df_raw[df_raw[g_col].isin(selected_groups)]

    if st.sidebar.button("🚀 Process & Generate"):
        with st.spinner("Analyzing text..."):
            df_final['cleaned'] = df_final[v_col].apply(lambda x: process_text(x, lang_choice, stop_list))
            st.session_state['processed_data'] = df_final

if 'processed_data' in st.session_state:
    df = st.session_state['processed_data']
    products = sorted(df[p_col].unique().astype(str))
    
    tab1, tab2 = st.tabs(["📊 Single Product Lab", "⚔️ Scent Comparison"])

    with tab1:
        target_p = st.selectbox("Focus on Product", products)
        p_text = " ".join(df[df[p_col].astype(str) == target_p]['cleaned'].astype(str))
        
        if p_text.strip():
            wc = make_cloud(p_text, font_path, palette_choice)
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
            st.pyplot(fig)
        else:
            st.warning("Not enough data for this selection.")

    with tab2:
        col1, col2 = st.columns(2)
        prod_a = col1.selectbox("Product A", products, index=0)
        prod_b = col2.selectbox("Product B", products, index=min(1, len(products)-1))
        
        text_a = " ".join(df[df[p_col].astype(str) == prod_a]['cleaned'].astype(str))
        text_b = " ".join(df[df[p_col].astype(str) == prod_b]['cleaned'].astype(str))
        
        if text_a and text_b:
            # Side by Side Clouds
            with col1:
                st.caption(f"Profile: {prod_a}")
                st.pyplot(plt.Figure()) # Placeholder to clear
                fig_a, ax_a = plt.subplots(); ax_a.imshow(make_cloud(text_a, font_path, palette_choice)); ax_a.axis("off")
                st.pyplot(fig_a)
            
            with col2:
                st.caption(f"Profile: {prod_b}")
                fig_b, ax_b = plt.subplots(); ax_b.imshow(make_cloud(text_b, font_path, palette_choice)); ax_b.axis("off")
                st.pyplot(fig_b)
            
            # Olfactive Proximity Calculation
            vec = TfidfVectorizer()
            matrix = vec.fit_transform([text_a, text_b])
            similarity = cosine_similarity(matrix)[0][1]
            
            st.divider()
            st.metric("Olfactive Similarity Score", f"{round(similarity * 100, 1)}%")
            st.progress(similarity)
            st.info("This score measures how similar the vocabulary profiles are between these two scents.")
