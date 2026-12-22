import streamlit as st

import api
import ui

try:
    models = api.models()
except api.ApiError as e:
    ui.handle_api_error(e)

default_model = next((m for m in models if m["default"]), models[0] if models else None)
ui.header("Analyse d'une radiographie", "Deep learning : 14 pathologies · Approche classique : anomalie oui / non",
          f"Modèle par défaut : {default_model['label']}" if default_model else "")

if not models:
    st.warning("Aucun modèle installé. Lancez : python scripts/prepare_models.py densenet121-none")
    st.stop()

names = {m["run"]: f"{m['label']} · {m['family']}" for m in models}
with st.container(border=True):
    col_file, col_model = st.columns([3, 2], gap="large")
    upload = col_file.file_uploader("Radiographie thoracique de face (PNG ou JPEG)", type=["png", "jpg", "jpeg"])
    run = col_model.selectbox("Modèle", list(names), index=models.index(default_model), format_func=names.get)
    col_model.write("")
    analyse = col_model.button("Lancer l'analyse", type="primary", icon=":material/play_arrow:",
                               disabled=upload is None, width="stretch")

if analyse:
    with st.spinner("Analyse en cours..."):
        try:
            data = upload.getvalue()
            st.session_state["last_analysis"] = (api.analyze(upload.name, data, upload.type or "image/png", run), data)
        except api.ApiError as e:
            ui.handle_api_error(e)

if "last_analysis" in st.session_state:
    analysis, data = st.session_state["last_analysis"]
    st.write("")
    ui.show_results(analysis, data)
    updated = ui.feedback_form(analysis)
    if updated is not analysis:
        st.session_state["last_analysis"] = (updated, data)
        st.rerun()
