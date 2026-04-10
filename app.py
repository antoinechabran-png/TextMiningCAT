import streamlit as st
import pandas as pd
import numpy as np
import re
import os

# Language Engines
import jieba
from pythainlp import word_tokenize as thai_tokenize
import arabic_reshaper
from bidi.algorithm import get_display

# Visualization
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Page Config ---
st.set_page_config(page_title="Eastern Verbatim Lab", layout="wide", page_icon="🏮")

# --- Font Handling (The "Tofu" Fix) ---
st.sidebar.header("🔡 Font Configuration")
st.sidebar.info("To avoid square boxes, upload a .ttf font file (e.g., NotoSans, Arial Unicode).")
uploaded_font = st.sidebar.file_uploader("Upload Unicode Font (.ttf)", type=["ttf"])

# If no font uploaded, try to find a system default (risky for ZH/TH/AR)
FONT_PATH = None
if uploaded_font:
    with open("temp_font.ttf", "wb") as f:
        f.write(uploaded_font.getbuffer())
    FONT_PATH = "temp_font.ttf"

# --- NLP Logic ---
def process_text(text, lang, stops):
    if not text or pd.isna(text): return ""
    text = str(text).strip()
    
    if lang == "Chinese":
        tokens = list(jieba.cut(text))
        tokens = [t.strip() for t in tokens if t.strip() not in stops and len(t.strip()) > 1]
        return " ".join(tokens)
    
    elif lang == "Thai":
        tokens = thai_tokenize(text, engine="newmm")
        tokens = [t.strip() for t in tokens if t.strip() not in stops and len(t.strip()) > 1]
        return " ".join(tokens)
    
    elif lang == "Arabic":
        # Arabic must be reshaped and handled with BiDi for WordCloud
        words = re.findall(r'[\u0600-\u06FF]+', text)
        cleaned = [w for w in words if w not in stops and len(w) > 0]
        # We reshape here so the WordCloud sees the joined letters correctly
        reshaped = [get_display(arabic_reshaper.reshape(w)) for w in cleaned]
        return " ".join(reshaped)
    
    return text

# --- Sidebar UI ---
with st.sidebar:
    st.header("⚙️ Data Settings")
    uploaded_file = st.file_uploader("Upload Verbatim Excel", type=["xlsx"])
    lang_choice = st.selectbox("Select Language", ["Chinese", "Thai", "Arabic"])
    
    st.divider()
    user_stops = st.text_area("Exclusions (comma separated)", "")
    stop_list = [s.strip() for s in user_stops.split(",") if s.strip()]

# --- Main App Logic ---
if uploaded_file:
    df_raw = pd.read_excel(uploaded_file)
    cols = df_raw.columns.tolist()
    
    v_col = st.sidebar.selectbox("Verbatim Column", cols)
    p_col = st.sidebar.selectbox("Product ID Column", cols)

    if st.sidebar.button("🚀 Run Analysis"):
        df_proc = df_raw.copy()
        df_proc['cleaned'] = df_proc[v_col].apply(lambda x: process_text(x, lang_choice, stop_list))
        df_proc = df_proc[df_proc['cleaned'] != ""]
        st.session_state['processed_df'] = df_proc

if 'processed_df' in st.session_state:
    df = st.session_state['processed_df']
    p_list = sorted(df[p_col].unique().astype(str))
    
    tab1, tab2 = st.tabs(["📊 Word Cloud", "⚔️ Comparison"])

    with tab1:
        target_p = st.selectbox("Select Fragrance", p_list)
        p_data = df[df[p_col].astype(str) == target_p]['cleaned']
        
        if not p_data.empty:
            full_text = " ".join(p_data)
            
            if not FONT_PATH:
                st.warning("⚠️ No font uploaded. You will likely see square boxes in the cloud.")

            try:
                wc = WordCloud(
                    font_path=FONT_PATH,
                    background_color="white",
                    width=1000,
                    height=600,
                    collocations=False
                ).generate(full_text)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.imshow(wc, interpolation='bilinear')
                ax.axis("off")
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Error generating cloud: {e}")
            
            # Show Frequencies
            st.subheader("Top Descriptors")
            words = full_text.split()
            freq = pd.Series(words).value_counts().reset_index()
            freq.columns = ['Descriptor', 'Count']
            st.dataframe(freq.head(10), use_container_width=True)
            
    with tab2:
        st.subheader("Olfactive Comparison")
        c1, c2 = st.columns(2)
        p_a = c1.selectbox("Product A", p_list, index=0)
        p_b = c2.selectbox("Product B", p_list, index=min(1, len(p_list)-1))
        
        text_a = " ".join(df[df[p_col].astype(str) == p_a]['cleaned'])
        text_b = " ".join(df[df[p_col].astype(str) == p_b]['cleaned'])
        
        if text_a and text_b:
            vec = TfidfVectorizer()
            matrix = vec.fit_transform([text_a, text_b])
            sim = cosine_similarity(matrix)[0][1]
            st.metric("Olfactive Profile Similarity", f"{round(sim*100, 1)}%")
            st.progress(sim)
