import html

import pandas as pd
import streamlit as st

import api
import ui

ui.header("Comparaison des approches", "La même radiographie analysée par l'approche classique et par le deep learning")

try:
    models = api.models()
except api.ApiError as e:
    ui.handle_api_error(e)
if not models:
    st.warning("Aucun modèle installé.")
    st.stop()

order = {"Classique": 0, "CNN": 1, "Transformer": 2}
models = sorted(models, key=lambda m: (order.get(m["family"], 3), m["label"]))
names = {m["run"]: f"{m['label']} · {m['family']}" for m in models}
default = [m["run"] for m in models if m["run"] in ("classique-svm", "densenet121-none", "swin-t-none")] or [models[0]["run"]]

with st.container(border=True):
    col_file, col_models = st.columns([3, 2], gap="large")
    upload = col_file.file_uploader("Radiographie thoracique de face (PNG ou JPEG)", type=["png", "jpg", "jpeg"])
    runs = col_models.multiselect("Modèles à comparer", list(names), default=default, format_func=names.get, max_selections=4)
    go = col_models.button("Comparer", type="primary", icon=":material/compare_arrows:",
                           disabled=upload is None or not runs, width="stretch")

if go:
    data = upload.getvalue()
    results = []
    progress = st.progress(0.0, text="Analyse en cours...")
    for i, run in enumerate(runs):
        try:
            results.append(api.analyze(upload.name, data, upload.type or "image/png", run))
        except api.ApiError as e:
            ui.handle_api_error(e)
        progress.progress((i + 1) / len(runs), text=f"{names[run]} terminé")
    progress.empty()
    st.session_state["comparison"] = (results, data)

if "comparison" not in st.session_state:
    st.stop()

results, data = st.session_state["comparison"]


def summary(a):
    r = a["results"]
    if a["mode"] == "classique":
        return {"anomalie": r["verdict"] == "anomalie", "score": r["probability"], "top": "– (non identifiée)"}
    df = ui.predictions_frame(r)
    suspects = df[df["Suspicion"].isin(["élevée", "à surveiller"])]
    best = df.sort_values("Probabilité", ascending=False).iloc[0]
    return {"anomalie": not suspects.empty, "score": float(best["Probabilité"]),
            "top": f"{best['Pathologie']} ({best['Probabilité']:.0%})"}


st.write("")
with st.container(border=True):
    st.markdown('<div class="mv-section">Synthèse</div>', unsafe_allow_html=True)
    table = pd.DataFrame([{"Modèle": a["model_label"], "Approche": "Classique" if a["mode"] == "classique" else "Deep learning",
                           "Anomalie détectée": "Oui" if s["anomalie"] else "Non",
                           "Pathologie la plus probable": s["top"], "Temps": f"{a['inference_ms']} ms",
                           "Analyse": f"n° {a['id']}"} for a, s in ((a, summary(a)) for a in results)])
    st.dataframe(table, hide_index=True, width="stretch")
    st.markdown('<div class="mv-note">Approche classique : probabilité qu\'une anomalie soit présente. Deep learning : '
                'une anomalie est signalée si au moins une pathologie est « à surveiller » ou « élevée ». '
                'Chaque analyse est enregistrée dans l\'historique.</div>', unsafe_allow_html=True)

st.write("")
columns = st.columns(len(results), gap="medium")
for col, a in zip(columns, results):
    with col:
        with st.container(border=True):
            family = "Approche classique" if a["mode"] == "classique" else "Deep learning"
            st.markdown(f'<div class="mv-section">{family}</div><h4 style="margin:0 0 .6rem">{html.escape(a["model_label"])}</h4>',
                        unsafe_allow_html=True)
            if a["mode"] == "classique":
                ui.verdict_card(a["results"], compact=True)
                try:
                    st.image(ui._mask(st.session_state.get("token"), a["id"]), width="stretch",
                             caption="Segmentation CLAHE + Otsu")
                except api.ApiError:
                    pass
            else:
                df = ui.predictions_frame(a["results"])
                ui.pills(df, "élevée", "Suspicion élevée")
                ui.pills(df, "à surveiller", "À surveiller")
                best = df.sort_values("Probabilité", ascending=False).iloc[0]
                try:
                    st.image(ui._gradcam(st.session_state.get("token"), a["id"], best["label"]), width="stretch",
                             caption=f"Grad-CAM : {best['Pathologie']}")
                except api.ApiError:
                    pass
st.markdown(f'<div class="mv-note">⚕️ {ui.DISCLAIMER}</div>', unsafe_allow_html=True)
