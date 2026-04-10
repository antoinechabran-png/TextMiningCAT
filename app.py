import streamlit as st
import pandas as pd
import numpy as np
import re
import io

# Language Specific Engines
import jieba
from pythainlp import word_tokenize as thai_tokenize
import arabic_reshaper
from bidi.algorithm import get_display

# Visualization & ML
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

# Page Config
st.set_page_config(page_title="Eastern Verbatim Lab", layout="wide", page_icon="🏮")

# --- CUSTOM FONT SETTING ---
# You must provide a path to a font that supports ZH, TH, and AR
# Example: "fonts/NotoSans-Bold.ttf"
FONT_PATH = None 

# --- NLP Logic for Eastern Languages ---

def process_text(text, lang, stops):
    if not text or pd.isna(text): return ""
    text = str(text).strip()
    
    if lang == "Chinese":
        # Segmentation using Jieba
        tokens = list(jieba.cut(text))
        tokens = [t.strip() for t in tokens if t.strip() not in stops and len(t.strip()) > 1]
        return " ".join(tokens)
    
    elif lang == "Thai":
        # Segmentation using PyThaiNLP
        tokens = thai_tokenize(text, engine="newmm")
        tokens = [t.strip() for t in tokens if t.strip() not in stops and len(t.strip()) > 1]
        return " ".join(tokens)
    
    elif lang == "Arabic":
        # Arabic Reshaping for Right-to-Left Visualization
        # We find Arabic words using regex
        words = re.findall(r'[\u0600-\u06FF]+', text)
        cleaned = [w for w in words if w not in stops and len(w) > 1]
        # Reshape and Fix Bidi for plotting
        reshaped_tokens = [get_display(arabic_reshaper.reshape(w)) for w in cleaned]
        return " ".join(reshaped_tokens)
    
    return text

# --- App Interface ---

st.title("🧪 Fragrance Verbatim Lab: Eastern Edition")
st.markdown("Specialized text mining for **Chinese, Thai, and Arabic** scripts.")

with st.sidebar:
    st.header("⚙️ Settings")
    uploaded_file = st.file_uploader("Upload Excel", type=["xlsx"])
    
    lang_choice = st.selectbox("Target Language", ["Chinese", "Thai", "Arabic"])
    
    st.divider()
    fmin = st.slider("Min Word Frequency", 1, 20, 3)
    palette = st.selectbox("Palette", ["viridis", "plasma", "inferno", "magma"])
    
    user_stops = st.text_area("Exclusion List (comma separated)", help="Add words to ignore")
    stop_list = [s.strip() for s in user_stops.split(",") if s.strip()]

if uploaded_file:
    df_raw = pd.read_excel(uploaded_file)
    cols = df_raw.columns.tolist()
    
    v_col = st.sidebar.selectbox("Verbatim Column", cols)
    p_col = st.sidebar.selectbox("Product ID Column", cols)

    if st.sidebar.button("🚀 Run Analysis"):
        with st.spinner("Processing scripts..."):
            df_proc = df_raw.copy()
            df_proc['cleaned'] = df_proc[v_col].apply(lambda x: process_text(x, lang_choice, stop_list))
            # Remove empty rows after cleaning
            df_proc = df_proc[df_proc['cleaned'] != ""]
            st.session_state['processed_df'] = df_proc

if 'processed_df' in st.session_state:
    df = st.session_state['processed_df']
    p_list = sorted(df[p_col].unique().astype(str))
    
    tab1, tab2, tab3 = st.tabs(["📊 Scent Cloud", "⚔️ Comparison", "🌐 Mapping"])

    with tab1:
        target_p = st.selectbox("Select Fragrance", p_list)
        p_data = df[df[p_col].astype(str) == target_p]['cleaned']
        
        if not p_data.empty:
            full_text = " ".join(p_data)
            
            # Create WordCloud
            wc = WordCloud(
                font_path=FONT_PATH, # Critical for non-Latin scripts
                background_color="white",
                width=1000,
                height=600,
                colormap=palette,
                collocations=False
            ).generate(full_text)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.imshow(wc, interpolation='bilinear')
            ax.axis("off")
            st.pyplot(fig)
            
            # Frequency Table
            words = full_text.split()
            freq = pd.Series(words).value_counts().reset_index()
            freq.columns = ['Descriptor', 'Count']
            st.dataframe(freq.head(15), use_container_width=True)
        else:
            st.warning("No data found for this selection.")

    with tab2:
        st.subheader("Olfactive Distance")
        c1, c2 = st.columns(2)
        p_a = c1.selectbox("Fragrance A", p_list, index=0)
        p_b = c2.selectbox("Fragrance B", p_list, index=min(1, len(p_list)-1))
        
        text_a = " ".join(df[df[p_col].astype(str) == p_a]['cleaned'])
        text_b = " ".join(df[df[p_col].astype(str) == p_b]['cleaned'])
        
        if text_a and text_b:
            vec = TfidfVectorizer()
            matrix = vec.fit_transform([text_a, text_b])
            sim = cosine_similarity(matrix)[0][1]
            st.metric("Profile Similarity", f"{round(sim*100, 1)}%")
            st.progress(sim)

    with tab3:
        st.subheader("Correspondence Map")
        # Grouped Analysis
        grouped = df.groupby(p_col)['cleaned'].apply(lambda x: " ".join(x))
        if len(grouped) >= 3:
            vec = CountVectorizer(min_df=fmin)
            X = vec.fit_transform(grouped).toarray()
            words = vec.get_feature_names_out()
            
            svd = TruncatedSVD(n_components=2)
            coords = svd.fit_transform(X)
            
            fig, ax = plt.subplots(figsize=(10, 7))
            ax.scatter(coords[:,0], coords[:,1], c='blue', s=100)
            for i, txt in enumerate(grouped.index):
                ax.text(coords[i,0], coords[i,1], txt, fontsize=12, fontweight='bold')
            
            plt.grid(alpha=0.3)
            st.pyplot(fig)
        else:
            st.info("Need at least 3 products for mapping.")

else:
    st.info("Please upload an Excel file and click 'Run Analysis' to begin.")
