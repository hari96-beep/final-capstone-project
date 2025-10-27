
# merged_healthcare_app_full.py
"""
Merged Healthcare Streamlit app — Chest X-ray (Grad-CAM), Patient Feedback Sentiment (BERT),
RAG Chatbot (sentence-transformers + faiss), Triage & Scheduler, LOS prediction.

Saved path (Colab): /content/drive/MyDrive/merged_healthcare_app_full.py
Run with (new Colab cell):
  !streamlit run /content/drive/MyDrive/merged_healthcare_app_full.py --server.port 8501 --server.address 0.0.0.0
"""

import os, sys, time, tempfile, json, random, inspect, re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import cv2
import streamlit as st

# ---------------- Try heavy libs gracefully ----------------
TF_AVAILABLE = True
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras import backend as K
    from tensorflow.keras.applications import EfficientNetB0
    K.set_image_data_format("channels_last")
except Exception:
    TF_AVAILABLE = False
    tf = None
    keras = None
    EfficientNetB0 = None

TORCH_AVAILABLE = True
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
except Exception:
    TORCH_AVAILABLE = False
    torch = None
    AutoTokenizer = None
    AutoModelForSequenceClassification = None
    TrainingArguments = None
    Trainer = None

EMB_AVAILABLE = True
try:
    from sentence_transformers import SentenceTransformer
    import faiss
except Exception:
    EMB_AVAILABLE = False
    SentenceTransformer = None
    faiss = None

# NLTK VADER
try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
except Exception:
    SentimentIntensityAnalyzer = None

# Common ML libs
from math import sqrt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---------------- Config ----------------
IMG_SIZE = (224, 224)
SEED = 42
random.seed(SEED); np.random.seed(SEED)
DEFAULT_EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------- Utilities ----------------
def is_image_file_str(name: str) -> bool:
    return any(str(name).lower().endswith(ext) for ext in ('.png','.jpg','.jpeg'))

def preprocess_to_rgb(img: np.ndarray, size=(224,224)) -> np.ndarray:
    if img is None:
        raise ValueError("Input image is None")
    arr = img.copy()
    if arr.ndim == 3:
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        else:
            arr = arr[...,0]
    arr = cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    stacked = np.stack([arr, arr, arr], axis=-1)
    return stacked.astype(np.float32)

def load_gray_image(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read: {path}")
    return img.astype(np.float32) / 255.0

# ---------------- Grad-CAM helpers ----------------
def _find_last_conv_layer(model: "tf.keras.Model"):
    for layer in reversed(model.layers):
        ln = getattr(layer, "name", "").lower()
        if "conv" in ln or "depthwise" in ln:
            return layer.name
    for layer in reversed(model.layers):
        try:
            if hasattr(layer.output_shape, "__len__") and len(layer.output_shape) == 4:
                return layer.name
        except Exception:
            continue
    return None

def make_gradcam_heatmap(img_array: np.ndarray, model, eps: float = 1e-8) -> np.ndarray:
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow not available for Grad-CAM.")
    if img_array.ndim != 4:
        raise ValueError("img_array must be shape (1,H,W,3)")
    conv_layer_tensor = None
    if hasattr(model, "_backbone_feat") and model._backbone_feat is not None:
        conv_layer_tensor = model._backbone_feat
    if conv_layer_tensor is None:
        last_conv_name = _find_last_conv_layer(model)
        if last_conv_name:
            try:
                conv_layer_tensor = model.get_layer(last_conv_name).output
            except Exception:
                conv_layer_tensor = None
    if conv_layer_tensor is None:
        raise RuntimeError("Could not locate a convolutional feature map in the model for Grad-CAM.")
    grad_model = tf.keras.models.Model([model.inputs], [conv_layer_tensor, model.output])
    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        conv_outputs, preds = grad_model(img_tensor, training=False)
        if preds.shape[-1] == 1:
            loss = preds[:, 0]
        else:
            loss = tf.reduce_max(preds, axis=1)
    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        raise RuntimeError("Gradients are None.")
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.tensordot(conv_outputs, pooled_grads, axes=[[2],[0]])
    heatmap = tf.squeeze(heatmap)
    max_val = tf.reduce_max(heatmap)
    min_val = tf.reduce_min(heatmap)
    denom = max_val - min_val
    heatmap = (heatmap - min_val) / (denom + eps)
    heatmap = tf.clip_by_value(heatmap, 0.0, 1.0)
    return heatmap.numpy()

def overlay_heatmap_on_image(img_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    h = cv2.resize((heatmap * 255).astype("uint8"), (img_rgb.shape[1], img_rgb.shape[0]))
    heat_color = cv2.applyColorMap(h, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heat_color.astype("float32"), alpha, img_rgb.astype("float32"), 1.0, 0)
    return overlay.astype("uint8")

# ---------------- Build TF model helper ----------------
def build_tf_model(num_classes: int):
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow not available.")
    input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)
    inp = keras.Input(shape=input_shape)
    try:
        base = EfficientNetB0(include_top=False, weights="imagenet", input_shape=input_shape)
    except Exception:
        base = EfficientNetB0(include_top=False, weights=None, input_shape=input_shape)
    base.trainable = False
    x = keras.applications.efficientnet.preprocess_input(inp)
    feat = base(x, training=False)
    gap = layers.GlobalAveragePooling2D()(feat)
    drop = layers.Dropout(0.3)(gap)
    out = layers.Dense(num_classes, activation="sigmoid")(drop)
    model = keras.Model(inp, out)
    model._backbone_feat = feat
    return model, base

# ---------------- RAG Index (fallback) ----------------
if EMB_AVAILABLE and SentenceTransformer is not None and faiss is not None:
    class RAGIndex:
        def __init__(self, corpus_dir: str, emb_model_name: str = DEFAULT_EMB_MODEL):
            self.corpus_dir = corpus_dir
            self.model = SentenceTransformer(emb_model_name)
            self.index = None
            self.chunks = []
            self.docid2meta = {}
        def _read_text(self, path):
            ext = os.path.splitext(path)[1].lower()
            if ext in [".md", ".txt"]:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read()
            if ext == ".pdf":
                try:
                    from PyPDF2 import PdfReader
                    reader = PdfReader(path)
                    out = []
                    for p in reader.pages:
                        out.append(p.extract_text() or "")
                    return "\n".join(out)
                except Exception:
                    return ""
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read()
            except Exception:
                return ""
        def _split_into_chunks(self, text, max_tokens=350, overlap=50):
            words = text.split()
            chunks = []
            i = 0
            while i < len(words):
                chunk = words[i:i+max_tokens]
                chunks.append(" ".join(chunk).strip())
                i += max_tokens - overlap if max_tokens - overlap > 0 else max_tokens
            return [c for c in chunks if c]
        def build(self):
            import glob, hashlib
            paths=[]
            for ext in ("*.md","*.txt","*.pdf"):
                paths += glob.glob(os.path.join(self.corpus_dir, ext))
            embeds=[]
            self.chunks=[]
            for p in paths:
                text = self._read_text(p)
                if not text:
                    continue
                doc_id = hashlib.md5(p.encode()).hexdigest()[:10]
                self.docid2meta[doc_id] = {"path": p, "name": os.path.basename(p)}
                for i,ch in enumerate(self._split_into_chunks(text)):
                    self.chunks.append({"doc_id":doc_id, "chunk_id":i, "text":ch, "source":os.path.basename(p)})
                    embeds.append(ch)
            if not embeds:
                self.chunks.append({"doc_id":"placeholder","chunk_id":0,"text":"Our hospital OPD hours are Monday–Saturday, 8 AM to 6 PM IST.","source":"faqs"})
                embeds = [self.chunks[0]["text"]]
            X = self.model.encode(embeds, convert_to_numpy=True, normalize_embeddings=True)
            dim = X.shape[1]
            idx = faiss.IndexFlatIP(dim)
            idx.add(X.astype("float32"))
            self.index = idx
        def retrieve(self, query: str, k: int = 5):
            if self.index is None:
                raise RuntimeError("Index not built.")
            q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
            D,I = self.index.search(q, min(k, len(self.chunks)))
            results=[]
            for score, idx in zip(D[0], I[0]):
                if idx == -1:
                    continue
                results.append((self.chunks[idx], float(score)))
            return results
    def grounded_answer(query, retrieved):
        citations=[]
        seen={}
        parts=[]
        for rank, (ch, score) in enumerate(retrieved, start=1):
            key = (ch["source"], ch["chunk_id"])
            if key in seen:
                continue
            seen[key] = len(citations) + 1
            citations.append({"n": seen[key], "source": ch["source"], "score": score})
            snippet = ch["text"].strip()
            if len(" ".join(parts) + " " + snippet) < 1200:
                parts.append(snippet + f" [{seen[key]}]")
        answer = " ".join(parts) if parts else "I couldn't find an exact match in the knowledge base. Please try rephrasing."
        return {"answer": answer, "citations": citations}
else:
    class RAGIndex:
        def __init__(self, corpus_dir: str, emb_model_name: str = ""):
            self.corpus_dir = corpus_dir
            self.chunks = [{"doc_id":"faqs","chunk_id":0,"text":"Our OPD hours are Monday–Saturday, 8 AM to 6 PM IST.","source":"faqs"}]
        def build(self): pass
        def retrieve(self, query, k=5):
            return [(self.chunks[0], 0.8)]
    def grounded_answer(query, retrieved):
        return {"answer": retrieved[0][0]["text"], "citations":[{"n":1,"source":retrieved[0][0]["source"], "score":retrieved[0][1]}]}

# ---------------- Triage & Scheduler ----------------
SPECIALTY_KEYWORDS = {
    "Cardiology":[r"chest pain", r"palpitation", r"shortness of breath", r"hypertension"],
    "Pulmonology":[r"cough", r"asthma", r"breathlessness", r"wheezing"],
    "Neurology":[r"headache", r"seizure", r"dizziness", r"stroke"],
    "Gastroenterology":[r"abdominal pain", r"diarrhea", r"vomiting", r"reflux"],
    "Orthopedics":[r"back pain", r"knee pain", r"fracture", r"sprain"],
    "Pediatrics":[r"child", r"baby", r"infant", r"pediatric"],
    "Dermatology":[r"rash", r"itch", r"acne", r"eczema"],
    "OB-GYN":[r"pregnancy", r"period", r"bleeding", r"pelvic pain"]
}
EMERGENCY_SYMPTOMS = [r"chest pain", r"severe headache", r"unconscious", r"confusion", r"shortness of breath"]
URGENT_SYMPTOMS = [r"high fever", r"persistent vomiting", r"dehydration"]

def triage_classify(symptoms_text: str):
    text = (symptoms_text or "").lower()
    def hit(patterns): return any(re.search(p, text) for p in patterns)
    if hit(EMERGENCY_SYMPTOMS):
        level = "EMERGENCY"; guidance = "Go to Emergency now or call local emergency services."
    elif hit(URGENT_SYMPTOMS):
        level = "URGENT (same day)"; guidance = "Seek urgent care today or consult our Emergency if symptoms worsen."
    else:
        level = "ROUTINE"; guidance = "Book a routine appointment within 1–7 days, or use teleconsultation."
    specialty = "General Medicine"
    for spec, patterns in SPECIALTY_KEYWORDS.items():
        if hit(patterns):
            specialty = spec; break
    return {"level": level, "specialty": specialty, "guidance": guidance}

def find_slot(df: pd.DataFrame, specialty: str, after_date: str = None):
    if df is None or df.empty:
        return {"found":False, "reason":"No scheduling data available."}
    q = df.copy()
    if "specialty" in q.columns:
        q = q[q["specialty"].str.contains(specialty, case=False, na=False)]
    if "available" in q.columns:
        q = q[q["available"].fillna(0).astype(float) > 0]
    if after_date and "date" in q.columns:
        try:
            ad = pd.to_datetime(after_date).date()
            q["date_parsed"] = pd.to_datetime(q["date"], errors="coerce").dt.date
            q = q[q["date_parsed"] >= ad]
        except Exception:
            pass
    if q.empty:
        return {"found":False, "reason":"No matching slots."}
    row = q.iloc[0]
    return {"found":True, "doctor":row.get("doctor","—"), "specialty":row.get("specialty",specialty),
            "date":row.get("date","—"), "start":row.get("start","—"), "end":row.get("end","—"), "location":row.get("location","—")}

# ---------------- Streamlit UI ----------------
st.set_page_config(layout="wide", page_title="Healthcare AI Suite")
st.title("Healthcare AI Suite — ChestXray + Sentiment + RAG + LOS")

col1, col2 = st.columns([3,1])
with col1:
    st.write("Environment status:")
    st.write(f"TensorFlow: {'available' if TF_AVAILABLE else 'missing'}")
    st.write(f"PyTorch/Transformers: {'available' if TORCH_AVAILABLE else 'missing'}")
    st.write(f"Embeddings/faiss: {'available' if EMB_AVAILABLE else 'missing'}")
with col2:
    st.write("Drive (Colab) detected?" )
    try:
        import google.colab
        st.write("Yes (Colab)")
    except Exception:
        st.write("No")

st.sidebar.markdown("---")
st.sidebar.write("Install notes for full features:")
st.sidebar.code("pip install tensorflow")
st.sidebar.code("pip install torch transformers")
st.sidebar.code("pip install sentence-transformers faiss-cpu")

tabs = st.tabs(["Chest X-ray", "Sentiment", "Chatbot & Triage", "LOS Prediction"])

# ---------------- Chest X-ray tab ----------------
with tabs[0]:
    st.header("Chest X-ray — Inference + Grad-CAM")
    if not TF_AVAILABLE:
        st.error("TensorFlow not installed. X-ray features disabled.")
    else:
        labels_file = st.file_uploader("Upload labels.json (optional, idx->label)", type=["json"])
        model_file = st.file_uploader("Upload full Keras model (.keras/.h5) (optional)", type=["keras","h5","hdf5","zip"])
        weights_file = st.file_uploader("Upload weights for rebuilt model (optional)", type=["h5","ckpt"])
        n_classes_manual = st.number_input("If no labels.json, num_classes", min_value=1, value=14)
        uploaded_images = st.file_uploader("Upload chest X-ray images (multiple)", type=["png","jpg","jpeg"], accept_multiple_files=True)
        load_btn = st.button("Load / Build X-ray model")
        predict_btn = st.button("Predict uploaded images")
        gradcam_toggle = st.checkbox("Enable Grad-CAM overlays", value=True)

        labels = None
        if labels_file:
            try:
                lbls = json.load(labels_file)
                if isinstance(lbls, dict):
                    idx_to_class = {int(k):v for k,v in lbls.items()}
                    labels = [idx_to_class[i] for i in sorted(idx_to_class.keys())]
                elif isinstance(lbls, list):
                    labels = lbls
            except Exception as e:
                st.warning(f"labels.json parse failed: {e}")
        if labels is None:
            labels = [f"class_{i}" for i in range(int(n_classes_manual))]

        if "xray_model" not in st.session_state:
            st.session_state.xray_model = None
            st.session_state.xray_loaded = False

        if load_btn:
            st.info("Loading or building model...")
            model = None
            if model_file:
                try:
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(model_file.name).suffix)
                    tmp.write(model_file.read()); tmp.flush(); tmp.close()
                    model = keras.models.load_model(tmp.name)
                    st.success("Loaded full model from uploaded file.")
                except Exception as e:
                    st.warning(f"Failed to load uploaded model: {e}")
                    model = None
            if model is None:
                try:
                    model, _ = build_tf_model(int(n_classes_manual))
                    if weights_file:
                        tmpw = tempfile.NamedTemporaryFile(delete=False, suffix=Path(weights_file.name).suffix)
                        tmpw.write(weights_file.read()); tmpw.flush(); tmpw.close()
                        try:
                            model.load_weights(tmpw.name)
                            st.success("Loaded weights into rebuilt model.")
                        except Exception as e:
                            st.warning(f"Failed loading weights: {e}")
                except Exception as e:
                    st.error(f"Failed building model: {e}")
                    model = None
            if model is not None:
                st.session_state.xray_model = model
                st.session_state.xray_loaded = True
                st.success("X-ray model ready.")
            else:
                st.session_state.xray_loaded = False

        def predict_from_file(file):
            data = file.read()
            arr = np.frombuffer(data, np.uint8)
            gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise RuntimeError("Could not decode image")
            img_rgb = preprocess_to_rgb(gray, IMG_SIZE)
            x = np.expand_dims(img_rgb, axis=0).astype(np.float32)
            return img_rgb, x

        if predict_btn:
            if not st.session_state.xray_loaded:
                st.error("Load/build model first.")
            elif not uploaded_images:
                st.warning("No images uploaded.")
            else:
                for f in uploaded_images:
                    try:
                        img_rgb, x = predict_from_file(f)
                        model = st.session_state.xray_model
                        prob = model.predict(x)[0]
                        st.image((img_rgb*255).astype("uint8"), width=250, caption=getattr(f,"name",str(f)))
                        topk = np.argsort(-prob)[:10]
                        st.write("Top predictions:")
                        for i in topk:
                            st.write(f"{labels[i]}: {prob[i]:.4f}")
                        if gradcam_toggle:
                            try:
                                heat = make_gradcam_heatmap(x, model)
                                overlay = overlay_heatmap_on_image((img_rgb*255).astype("uint8"), cv2.resize(heat, (IMG_SIZE[1], IMG_SIZE[0])))
                                st.image(overlay, width=350, caption="Grad-CAM overlay")
                            except Exception as e:
                                st.warning(f"Grad-CAM failed: {e}")
                    except Exception as e:
                        st.error(f"Processing failed: {e}")

# ---------------- Sentiment tab ----------------
with tabs[1]:
    st.header("Patient Feedback Sentiment (BERT) — train & inference")
    st.write("Upload CSV with text column (auto-detected). If Transformers not installed, use Mock Mode.")
    csv_file = st.file_uploader("Upload CSV", type=["csv"])
    use_vader = st.checkbox("Use VADER weak-labeling if label missing", value=True)
    model_name = st.text_input("Transformer model name", value="bert-base-uncased")
    epochs = st.number_input("Epochs", min_value=1, max_value=10, value=2)
    batch_size = st.number_input("Batch size", min_value=4, max_value=64, value=16)
    max_len = st.number_input("Max tokens", min_value=32, max_value=512, value=128)
    mock_mode = False
    if not TORCH_AVAILABLE:
        st.warning("PyTorch/Transformers missing — enabling Mock Mode (UI-only).")
        mock_mode = st.checkbox("Enable Mock Mode (no torch)", value=True)
    train_btn = st.button("Train sentiment model")
    predict_btn = st.button("Predict CSV (full)")

    df_sent = None
    if csv_file:
        try:
            df_sent = pd.read_csv(csv_file)
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
    if df_sent is None:
        st.info("Upload CSV to proceed.")
    else:
        st.write("Columns:", df_sent.columns.tolist())
        # guess text/label columns
        def guess_column(cols, candidates):
            low = [c.lower() for c in cols]
            for cand in candidates:
                if cand in low: return cols[low.index(cand)]
            for c in cols:
                cl = c.lower()
                for cand in candidates:
                    if cand in cl: return c
            return None
        TEXT_CANDS = ["feedback","review","comment","patient_feedback","text","notes","remarks","message","content","summary","description"]
        LABEL_CANDS = ["label","sentiment","polarity","target","y"]
        tc = guess_column(df_sent.columns.tolist(), TEXT_CANDS)
        lc = guess_column(df_sent.columns.tolist(), LABEL_CANDS)
        st.write("Guessed text column:", tc, "| guessed label column:", lc)
        if tc is None:
            st.error("No text column detected. Rename column to one containing 'text' or 'feedback'.")
        else:
            labels_series = None
            if lc and lc in df_sent.columns:
                vals = df_sent[lc].astype(str).fillna("")
                mapping = {"negative":0,"neg":0,"-1":0,"0":0,"neutral":1,"neu":1,"1":1,"positive":2,"pos":2,"2":2}
                labs=[]
                for v in vals:
                    s = v.strip().lower()
                    if s in mapping:
                        labs.append(mapping[s])
                    else:
                        try:
                            x = int(float(s)); labs.append(x if x in (0,1,2) else None)
                        except: labs.append(None)
                labels_series = labs
            if (labels_series is None or any(l is None for l in labels_series)) and use_vader and SentimentIntensityAnalyzer is not None:
                st.info("Applying VADER weak-labels.")
                sia = SentimentIntensityAnalyzer()
                labels_series = []
                for t in df_sent[tc].astype(str).fillna(""):
                    c = sia.polarity_scores(t)["compound"]
                    labels_series.append(0 if c <= -0.2 else 2 if c >= 0.2 else 1)
            if labels_series is None:
                st.warning("No labels available; training disabled. Use mock-mode or add labels.")
            else:
                data_df = pd.DataFrame({"text": df_sent[tc].astype(str).fillna(""), "label": labels_series})
                st.write("Prepared dataset size:", len(data_df))
                if mock_mode:
                    if st.button("Run Mock Inference on CSV"):
                        rng = np.random.default_rng(1234)
                        probs = rng.random((len(data_df), 3)); probs = probs / probs.sum(axis=1, keepdims=True)
                        preds = np.argmax(probs, axis=1)
                        out_df = df_sent.copy()
                        out_df["sentiment"] = [ ["negative","neutral","positive"][i] for i in preds ]
                        out_df["prob_negative"] = probs[:,0]; out_df["prob_neutral"] = probs[:,1]; out_df["prob_positive"] = probs[:,2]
                        st.success("Mock predictions generated.")
                        st.dataframe(out_df.head())
                else:
                    if not TORCH_AVAILABLE:
                        st.info("Install torch & transformers to enable real training/prediction.")
                    else:
                        # full training/inference
                        if train_btn:
                            st.info("Tokenizing and preparing data (may take time)...")
                            tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
                            def tokenize_df(df_):
                                enc = tokenizer(df_["text"].tolist(), truncation=True, padding=True, max_length=int(max_len), return_tensors="pt")
                                enc["labels"] = torch.tensor(df_["label"].values, dtype=torch.long)
                                return enc
                            from sklearn.model_selection import train_test_split
                            if data_df["label"].nunique() >= 2:
                                train_df, val_df = train_test_split(data_df, test_size=0.2, random_state=SEED, stratify=data_df["label"])
                            else:
                                train_df, val_df = train_test_split(data_df, test_size=0.2, random_state=SEED)
                            train_enc = tokenize_df(train_df); val_enc = tokenize_df(val_df)
                            class DictDS(torch.utils.data.Dataset):
                                def __init__(self, enc): self.enc = enc
                                def __len__(self): return self.enc["input_ids"].shape[0]
                                def __getitem__(self, i): return {k: v[i] for k,v in self.enc.items()}
                            train_ds = DictDS(train_enc); val_ds = DictDS(val_enc)
                            model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
                            device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device)
                            from sklearn.utils.class_weight import compute_class_weight
                            cls_w = torch.tensor([1.0,1.0,1.0], dtype=torch.float).to(device)
                            class WeightedTrainer(Trainer):
                                def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
                                    labels = inputs.pop("labels")
                                    inputs = {k: v.to(model.device) for k, v in inputs.items()}
                                    outputs = model(**inputs)
                                    logits = outputs.logits
                                    loss_fct = torch.nn.CrossEntropyLoss(weight=cls_w)
                                    loss = loss_fct(logits.view(-1, 3), labels.view(-1).to(model.device))
                                    return (loss, outputs) if return_outputs else loss
                            sig = inspect.signature(TrainingArguments.__init__)
                            allowed = set(sig.parameters.keys())
                            out_dir = Path("sentiment_model")
                            base_kwargs = dict(output_dir=str(out_dir), num_train_epochs=int(epochs), per_device_train_batch_size=int(batch_size), per_device_eval_batch_size=int(batch_size), learning_rate=float(2e-5), logging_steps=50)
                            args_kwargs = dict(base_kwargs)
                            if "evaluation_strategy" in allowed and "save_strategy" in allowed:
                                args_kwargs.update({"evaluation_strategy":"epoch", "save_strategy":"epoch"})
                            if "report_to" in allowed:
                                args_kwargs["report_to"]="none"
                            if "load_best_model_at_end" in allowed:
                                args_kwargs["load_best_model_at_end"]=True
                            args = TrainingArguments(**{k:v for k,v in args_kwargs.items() if k in allowed})
                            trainer = WeightedTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, tokenizer=tokenizer)
                            trainer.train()
                            trainer.save_model(str(out_dir)); tokenizer.save_pretrained(str(out_dir))
                            st.success(f"Training done. Saved model to: {out_dir}")
                        if predict_btn:
                            out_dir = Path("sentiment_model")
                            if not out_dir.exists():
                                st.error("No saved sentiment model found. Train first.")
                            else:
                                tokenizer = AutoTokenizer.from_pretrained(str(out_dir))
                                model = AutoModelForSequenceClassification.from_pretrained(str(out_dir))
                                device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device)
                                texts = data_df["text"].tolist()
                                pred_out=[]; prob_out=[]
                                model.eval()
                                for i in range(0, len(texts), 64):
                                    batch = texts[i:i+64]
                                    enc = tokenizer(batch, padding=True, truncation=True, max_length=int(max_len), return_tensors="pt")
                                    enc = {k: v.to(device) for k,v in enc.items()}
                                    with torch.no_grad():
                                        out = model(**enc).logits
                                        p = torch.softmax(out, dim=-1).cpu().numpy()
                                    prob_out.extend(p.tolist()); pred_out.extend(np.argmax(p, axis=-1).tolist())
                                pred_names = [["negative","neutral","positive"][i] for i in pred_out]
                                out_df = df_sent.copy()
                                out_df["sentiment"] = pred_names
                                out_df["prob_negative"] = [p[0] for p in prob_out]; out_df["prob_neutral"] = [p[1] for p in prob_out]; out_df["prob_positive"] = [p[2] for p in prob_out]
                                save_path = Path("sentiment_predictions.csv")
                                out_df.to_csv(save_path, index=False)
                                st.success(f"Saved predictions to: {save_path}")

# ---------------- Chatbot & Triage tab ----------------
with tabs[2]:
    st.header("RAG Chatbot — Patient FAQ + Triage + Schedule")
    corpus_dir = st.text_input("Corpus folder (md/txt/pdf)", value=str(Path.cwd() / "corpus"))
    emb_model_name = st.text_input("Embedding model name", value=DEFAULT_EMB_MODEL)
    build_idx = st.button("Build / Rebuild index")
    if "rag" not in st.session_state:
        st.session_state.rag = None
    if build_idx or st.session_state.rag is None:
        try:
            st.session_state.rag = RAGIndex(corpus_dir, emb_model_name)
            st.write("Building index (may take time)...")
            st.session_state.rag.build()
            st.success("Index built.")
        except Exception as e:
            st.error(f"Index build failed (fallback): {e}")
            st.session_state.rag = RAGIndex(corpus_dir, emb_model_name)
    query = st.text_input("Ask about hospital policies, OPD hours, triage questions, etc.")
    k = st.slider("Retrieve top k", 1, 10, 4)
    if st.button("Ask chatbot") and query.strip():
        try:
            retrieved = st.session_state.rag.retrieve(query, k=k)
            synth = grounded_answer(query, retrieved)
            st.markdown("### Answer")
            st.write(synth["answer"])
            if synth.get("citations"):
                st.markdown("### Citations")
                for c in synth["citations"]:
                    st.write(f"[{c['n']}] {c['source']} (score: {c['score']:.3f})")
        except Exception as e:
            st.error(f"Chatbot retrieval failed: {e}")

    st.markdown("---")
    st.subheader("Triage (prototype)")
    symptoms = st.text_area("Describe symptoms (duration, severity):")
    if st.button("Classify symptoms"):
        if not symptoms.strip():
            st.error("Enter symptoms text.")
        else:
            res = triage_classify(symptoms)
            st.write("**Triage level:**", res["level"])
            st.write("**Suggested specialty:**", res["specialty"])
            st.write("**Guidance:**", res["guidance"])

    st.markdown("---")
    st.subheader("Find appointments from hospital.csv")
    csv_path_input = st.text_input("Path to hospital.csv (optional)", value=str(Path.cwd() / "data" / "hospital.csv"))
    desired_spec = st.text_input("Desired specialty", value="General Medicine")
    after_date = st.date_input("Find slots after date", value=pd.Timestamp("today").date())
    if st.button("Find slot"):
        if not os.path.exists(csv_path_input):
            st.error("hospital.csv not found at that path.")
        else:
            df_sched = pd.read_csv(csv_path_input)
            slot = find_slot(df_sched, desired_spec, after_date=str(after_date))
            if slot.get("found"):
                st.success(f"Next available: Dr. {slot['doctor']} — {slot['specialty']} on {slot['date']} from {slot['start']} to {slot['end']} at {slot['location']}")
            else:
                st.error(slot.get("reason","No slot found."))

# ---------------- LOS Prediction tab ----------------
with tabs[3]:
    st.header("Length of Stay (LOS) prediction — Train & Evaluate")
    st.write("Upload CSV with admittime & dischtime, or use demo dataset.")
    los_csv = st.file_uploader("Upload CSV for LOS", type=["csv"])
    run_demo = st.checkbox("Use demo synthetic dataset", value=False)

    df_los = None
    if run_demo:
        n = 300
        rng = np.random.default_rng(1234)
        df_los = pd.DataFrame({
            "admittime": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0,30,size=n), unit="D"),
            "dischtime": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(1,30,size=n), unit="D"),
            "valuenum": rng.normal(100,15,size=n),
            "age": rng.integers(18,90,size=n),
            "gender_F": rng.integers(0,2,size=n),
            "gender_M": rng.integers(0,2,size=n)
        })
    else:
        if los_csv:
            try:
                df_los = pd.read_csv(los_csv)
            except Exception as e:
                st.error(f"Failed to read CSV: {e}")

    if df_los is None:
        st.info("Upload CSV or enable demo mode.")
    else:
        st.write("Columns:", df_los.columns.tolist())
        for col in ["admittime","dischtime"]:
            if col in df_los.columns:
                df_los[col] = pd.to_datetime(df_los[col], errors='coerce')
        df_los = df_los.dropna(subset=["admittime","dischtime"]).copy()
        df_los["LOS_days"] = (df_los["dischtime"] - df_los["admittime"]).dt.total_seconds() / (24*3600)
        df_los = df_los[(df_los["LOS_days"] >= 0) & (df_los["LOS_days"] <= 365)].copy()
        st.write(f"Valid rows: {len(df_los)}")
        numeric_cols = df_los.select_dtypes(include=[np.number]).columns.tolist()
        defaults = ["valuenum","age","gender_F","gender_M"]
        for d in defaults:
            if d not in df_los.columns:
                df_los[d] = 0
                if d not in numeric_cols: numeric_cols.append(d)
        chosen = st.multiselect("Numeric features", options=numeric_cols, default=defaults)
        test_size = st.slider("Test fraction", 0.05, 0.5, 0.2)
        seed = st.number_input("Random seed", value=42)
        if st.button("Train LOS models"):
            if not chosen:
                st.error("Select features.")
            else:
                X = df_los[chosen].fillna(0).values
                y = df_los["LOS_days"].values
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=float(test_size), random_state=int(seed))
                models = {
                    "LinearRegression": LinearRegression(),
                    "Ridge": Ridge(alpha=1.0),
                    "Lasso": Lasso(alpha=0.001, max_iter=10000),
                    "ElasticNet": ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000)
                }
                results = {}
                for name, m in models.items():
                    m.fit(X_train, y_train)
                    p = m.predict(X_test)
                    mae = mean_absolute_error(y_test, p)
                    rmse = sqrt(mean_squared_error(y_test, p))
                    results[name] = {"model": m, "mae": mae, "rmse": rmse}
                    st.write(f"{name} — MAE: {mae:.3f}, RMSE: {rmse:.3f}")
                best = min(results.items(), key=lambda kv: kv[1]["rmse"])
                st.success(f"Best: {best[0]} (RMSE={best[1]['rmse']:.3f})")
                save_dir = Path("los_models")
                try:
                    import google.colab  # type: ignore
                    save_dir = Path("/content/drive/MyDrive/los_models")
                except Exception:
                    pass
                save_dir.mkdir(parents=True, exist_ok=True)
                try:
                    import joblib
                    for name, info in results.items():
                        joblib.dump(info["model"], save_dir / f"{name}.joblib")
                    st.info(f"Saved models to: {save_dir}")
                except Exception as e:
                    st.warning(f"Could not save models: {e}")
                st.session_state.los_models = {name: info["model"] for name, info in results.items()}
                st.session_state.los_features = chosen
        st.markdown("---")
        st.subheader("Single-sample prediction")
        if "los_models" not in st.session_state:
            st.info("Train models to enable predictions.")
        else:
            chosen_models = st.multiselect("Models", options=list(st.session_state.los_models.keys()), default=list(st.session_state.los_models.keys()))
            input_vals = {}
            cols = st.session_state.los_features
            for c in cols:
                v = st.text_input(c, value="0", key=f"inp_{c}")
                try:
                    input_vals[c] = float(v)
                except:
                    input_vals[c] = 0.0
            if st.button("Predict sample LOS"):
                Xs = np.array([input_vals[c] for c in cols]).reshape(1, -1)
                out = {}
                for mname in chosen_models:
                    m = st.session_state.los_models.get(mname)
                    try:
                        out[mname] = float(m.predict(Xs)[0])
                    except Exception as e:
                        out[mname] = f"error: {e}"
                st.json(out)

st.sidebar.markdown("---")
st.sidebar.write("If heavy libs missing, install in the environment where Streamlit runs:")
st.sidebar.code("pip install tensorflow")
st.sidebar.code("pip install torch transformers")
st.sidebar.code("pip install sentence-transformers faiss-cpu")
