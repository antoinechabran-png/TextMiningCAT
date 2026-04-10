import streamlit as st
import pandas as pd
import requests
import os
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from wordcloud import WordCloud

# Language Engines
import jieba
from pythainlp import word_tokenize as thai_tokenize
import arabic_reshaper
from bidi.algorithm import get_display

# --- FONT MAPPER (Google Noto Fonts from GitHub) ---
FONT_URLS = {
    "Chinese": "https://github.com/googlefonts/noto-cjk/raw/main/Sans/SubsetOTF/SC/NotoSansSC-Regular.otf",
    "Thai": "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/NotoSansThai/NotoSansThai-Regular.ttf",
    "Arabic": "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/NotoSansArabic/NotoSansArabic-Regular.ttf"
}

@st.cache_data(show_spinner="Downloading Language Font...")
def download_font(lang):
    url = FONT_URLS.get(lang)
    font_filename = f"noto_{lang.lower()}.ttf"
    
    if not os.path.exists(font_filename):
        response = requests.get(url)
        with open(font_filename, "wb") as f:
            f.write(response.content)
    
    # Register with Matplotlib
    fe = fm.FontEntry(fname=font_filename, name=f'Noto{lang}')
    fm.fontManager.ttflist.insert(0, fe)
    plt.rcParams['font.family'] = fe.name
    return font_filename

# --- NLP ENGINE ---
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
        # Fix Arabic for WordCloud (Reshape + Bidi)
        reshaped = [arabic_reshaper.reshape(w) for w in words if w not in stops]
        return " ".join([get_display(w) for w in reshaped])
    
    return text

# --- UI SETUP ---
st.title("🧪 Auto-Font Eastern Lab")

with st.sidebar:
    st.header("⚙️ Configuration")
    lang_choice = st.selectbox("Dataset Language", ["Chinese", "Thai", "Arabic"])
    uploaded_file = st.file_uploader("Upload Excel", type=["xlsx"])
    
    st.divider()
    user_stops = st.text_area("Exclusions (comma separated)", "")
    stop_list = [s.strip() for s in user_stops.split(",") if s.strip()]

if uploaded_file:
    # 1. Automatically download and register the right font
    current_font_path = download_font(lang_choice)
    
    df_raw = pd.read_excel(uploaded_file)
    v_col = st.selectbox("Verbatim Column", df_raw.columns)
    p_col = st.selectbox("Product ID Column", df_raw.columns)

    if st.button("🚀 Analyze with Auto-Font"):
        df_proc = df_raw.copy()
        df_proc['cleaned'] = df_proc[v_col].apply(lambda x: process_text(x, lang_choice, stop_list))
        
        # Visualize
        target_p = df_proc[p_col].iloc[0] # Just taking the first for example
        full_text = " ".join(df_proc['cleaned'].astype(str))
        
        if full_text.strip():
            wc = WordCloud(
                font_path=current_font_path,
                background_color="white",
                width=1000, height=600,
                collocations=False
            ).generate(full_text)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.imshow(wc, interpolation='bilinear')
            ax.axis("off")
            st.pyplot(fig)
            
            st.success(f"Successfully rendered {lang_choice} using Noto Sans.")
        else:
            st.error("Text cleaning returned empty results.")
