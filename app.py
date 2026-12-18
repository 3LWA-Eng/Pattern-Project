import datetime
import io
import os

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

from train_models import DISEASE_CLASSES, FEATURE_COUNT, MODEL_PATH, feature_extraction, preprocessing


st.set_page_config(page_title="Wheat Disease Classifier", page_icon="🌾", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem;}
    .hero {background: linear-gradient(120deg,#14532d,#4d7c0f); padding: 22px 28px;
           border-radius: 14px; color: white; margin-bottom: 18px;}
    .hero h1 {margin: 0; font-size: 1.9rem;}
    .hero p {margin: 4px 0 0 0; opacity: .85;}
    div[data-testid="stMetric"] {background: rgba(120,160,80,.10); padding: 12px 16px;
           border-radius: 12px; border: 1px solid rgba(120,160,80,.35);}
    </style>
    <div class="hero"><h1>🌾 Wheat Disease Classifier</h1>
    <p>Select a saved model, upload a wheat leaf image, and inspect its prediction.</p></div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file():
    st.info("Run python train_models.py in the project folder to create the saved models.")
    st.stop()

file_stat = MODEL_PATH.stat()
version = (file_stat.st_mtime_ns, file_stat.st_size)
load_bundle = st.cache_resource(
    show_spinner="Loading saved models...", max_entries=1,
    hash_funcs={type(MODEL_PATH): os.path.getmtime},
)(joblib.load)
bundle = load_bundle(MODEL_PATH)
model_names = ("SVM", "KNN", "Naive Bayes")
if (tuple(bundle.get("classes", ())) != DISEASE_CLASSES
        or bundle.get("preprocessing_version") != 2 or bundle["feature_count"] != FEATURE_COUNT
        or not all(name in bundle["models"] for name in model_names)):
    st.info("Run python train_models.py to save SVM, KNN and Naive Bayes.")
    st.stop()

ss = st.session_state
if ss.get("model_version") != version:
    ss.model_version = version
    ss.history = []
models = {name: bundle["models"][name] for name in model_names}
data = bundle["data"]
classes = bundle["classes"]
train_count = len(data["train"][1])

with st.sidebar:
    st.header("🧠 Model")
    model_choice = st.selectbox("Model for prediction", list(models))
    aliases = st.text_input("Class names (optional, comma separated, in label order)",
                            help=", ".join(classes))
display_labels = classes
if aliases.strip():
    names = [part.strip() for part in aliases.split(",")]
    if len(names) == len(classes) and all(names) and len(set(names)) == len(names):
        display_labels = names
    else:
        st.sidebar.warning(f"Enter {len(classes)} distinct, nonempty names.")
names_map = dict(zip(classes, display_labels))

res = models[model_choice]
pipe = res["pipeline"]

tab_pred, tab_metrics, tab_compare, tab_data = st.tabs(
    ["🔍 Predict", "📊 Metrics", "⚖️ Compare models", "🗂️ Data & export"])

with tab_pred:
    st.caption("Supported diseases: " + ", ".join(label.replace("_", " ").title() for label in classes))
    files = st.file_uploader("Upload one or more wheat leaf images",
                             type=["jpg", "jpeg", "png", "bmp", "webp"], accept_multiple_files=True)
    if st.button("Predict", type="primary", disabled=not files):
        for file in files:
            contents = file.getvalue()
            try:
                rgb = preprocessing(contents)
                features = feature_extraction(rgb)
                features = features.reshape(1, -1)
                predicted = pipe.predict(features)[0]
            except (ValueError, cv2.error) as error:
                st.error(f"{file.name}: {error}")
                continue

            c1, c2, c3 = st.columns([1, 1, 1.4])
            c1.image(contents, caption=file.name, alt=f"Wheat sample submitted for prediction: {file.name}", width="stretch")
            c2.metric(f"{model_choice} prediction", names_map[predicted])
            if hasattr(pipe, "predict_proba"):
                scores = pipe.predict_proba(features)[0]
                score_name = "Probability"
            else:
                decision = pipe.decision_function(features)
                scores = np.array([-decision[0], decision[0]]) if decision.ndim == 1 else decision[0]
                score_name = "Decision score"
            index = list(pipe.classes_).index(predicted)
            score = float(scores[index])
            c2.metric(score_name, f"{score:.1%}" if score_name == "Probability" else f"{score:.3f}")
            order = np.argsort(scores)[::-1][:5]
            top = pd.DataFrame({
                "Class": [names_map[label] for label in pipe.classes_[order]],
                score_name: scores[order],
            }).set_index("Class")
            c3.caption(f"Top-{len(order)} classes")
            c3.bar_chart(top, alt=f"Highest class scores from {model_choice} for this sample.")
            ss.history.append({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                               "file": file.name, "model": model_choice,
                               "prediction": names_map[predicted], "score type": score_name, "score": score})
            st.divider()

    if ss.history:
        with st.expander("Prediction history"):
            hist = pd.DataFrame(ss.history)
            st.dataframe(hist, alt="Recorded predictions by file and model.", width="stretch")
            st.download_button("Download CSV", hist.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")

with tab_metrics:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Validation accuracy", f"{res['valid_acc']:.2%}")
    m2.metric("Test accuracy", f"{res['test_acc']:.2%}")
    m3.metric("Test F1 (weighted)", f"{res['test_f1']:.2%}")
    m4.metric("Fit / tuning time", f"{res['train_time']:.1f}s")
    st.caption(f"Parameters: `{res['params']}` | Feature transformation: {res['scaler']}")

    split = st.radio("Split", ["test", "valid"], horizontal=True)
    left, right = st.columns([1, 1])
    with left:
        fig, ax = plt.subplots(figsize=(max(6, len(classes) * 0.9),) * 2)
        ConfusionMatrixDisplay(res[f"{split}_cm"], display_labels=display_labels).plot(
            ax=ax, xticks_rotation=45, cmap="Greens", values_format="d", colorbar=False,
        )
        ax.set_title(f"{model_choice} - {split} confusion matrix")
        fig.tight_layout()
        st.pyplot(fig, alt=f"Actual versus predicted classes for {model_choice} on {split}.")
        plt.close(fig)
    with right:
        rep = pd.DataFrame(res[f"{split}_report"]).T.rename(index=names_map)
        st.dataframe(rep.style.format("{:.3f}"), alt=f"Per-class {split} scores and sample counts.", width="stretch")
        per_class = rep.loc[display_labels, "f1-score"]
        st.caption("F1-score per class")
        st.bar_chart(per_class, alt=f"F1 scores by class for {model_choice} on {split}.")


with tab_compare:
    rows = [{"Model": k, "Valid acc": v["valid_acc"], "Test acc": v["test_acc"],
             "Test F1": v["test_f1"], "Train time (s)": v["train_time"],
             "Params": str(v["params"])} for k, v in models.items()]
    df = pd.DataFrame(rows).set_index("Model")
    st.dataframe(df.style.format({"Valid acc": "{:.2%}", "Test acc": "{:.2%}",
                                  "Test F1": "{:.2%}", "Train time (s)": "{:.1f}"}),
                 alt="Model accuracy, weighted F1 and fitting times.", width="stretch")
    st.bar_chart(df[["Valid acc", "Test acc"]], alt="Validation and test accuracies for each model.")


with tab_data:
    d1, d2, d3 = st.columns(3)
    d1.metric("Train samples", train_count)
    d2.metric("Valid / Test", f"{len(data['valid'][1])} / {len(data['test'][1])}")
    d3.metric("Feature dim", bundle["feature_count"])
    counts = pd.Series(data["train"][1]).value_counts().sort_index().rename(index=names_map)
    st.caption("Class distribution (train)")
    st.bar_chart(counts, alt="Training image counts per class.")

    st.subheader("Export trained model")
    if st.button(f"Prepare {model_choice} download"):
        buf = io.BytesIO()
        joblib.dump(pipe, buf)
        st.download_button(f"Download {model_choice} (.pkl)", buf.getvalue(),
                           f"{model_choice.lower().replace(' ', '_')}_wheat_disease_model.pkl")
