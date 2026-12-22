from datetime import datetime

import pandas as pd
import streamlit as st

import api
import ui

user = st.session_state["user"]
is_admin = user["role"] == "admin"
ui.header("Historique des analyses", "Retrouvez vos analyses, revoyez les résultats et donnez votre avis",
          "Vue administrateur" if is_admin else "")

try:
    models = {m["run"]: m["label"] for m in api.models()}
except api.ApiError as e:
    ui.handle_api_error(e)

with st.container(border=True):
    c1, c2, c3, c4 = st.columns([3, 2, 2, 2], gap="medium")
    q = c1.text_input("Rechercher un fichier", placeholder="ex. 00001075")
    model_run = c2.selectbox("Modèle", [None] + list(models), format_func=lambda r: "Tous" if r is None else models.get(r, r))
    feedback = c3.selectbox("Avis du médecin", [None, "aucun", "valide", "corrige"],
                            format_func=lambda v: {None: "Tous", "aucun": "Sans avis", "valide": "Validé",
                                                   "corrige": "Corrigé"}[v])
    all_users = c4.toggle("Tous les médecins", disabled=not is_admin, help="Réservé aux administrateurs")

try:
    items = api.search_analyses(all_users=all_users, q=q or None, model_run=model_run, feedback=feedback)
except api.ApiError as e:
    ui.handle_api_error(e)

if not items:
    st.info("Aucune analyse ne correspond. Lancez une analyse depuis la page Analyse.")
    st.stop()


def short(analysis, level):
    if analysis.get("mode") == "classique":
        if level != "élevée":
            return "–"
        return "Anomalie (classique)" if analysis["results"].get("verdict") == "anomalie" else "Normal (classique)"
    df = ui.predictions_frame(analysis["results"])
    names = df[df["Suspicion"] == level]["Pathologie"].tolist()
    return ", ".join(names) if names else "–"


def when(value):
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return value


rows = pd.DataFrame([{
    "N°": a["id"], "Date": when(a["created_at"]), "Fichier": a["filename"], "Modèle": a["model_label"],
    "Suspicion élevée": short(a, "élevée"), "À surveiller": short(a, "à surveiller"),
    "Avis": ui.FEEDBACK_LABELS.get(a.get("feedback_status"), "En attente"), "Médecin": a.get("user_name", ""),
} for a in items])
if not all_users:
    rows = rows.drop(columns=["Médecin"])

c1, c2, c3 = st.columns(3)
c1.metric("Analyses", len(items))
c2.metric("Avec avis du médecin", sum(1 for a in items if a.get("feedback_status")))
c3.metric("Corrigées", sum(1 for a in items if a.get("feedback_status") == "corrige"))

event = st.dataframe(rows, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                     column_config={"N°": st.column_config.NumberColumn(width="small")})
st.caption("Cliquez sur une ligne pour revoir l'analyse.")

selected = event.selection.rows
if selected:
    analysis_id = int(rows.iloc[selected[0]]["N°"])
    try:
        analysis = api.analysis(analysis_id)
        image = api.analysis_image(analysis_id)
    except api.ApiError as e:
        ui.handle_api_error(e)
    st.divider()
    st.markdown(f"#### Analyse n° {analysis_id}")
    ui.show_results(analysis, image)
    if ui.feedback_form(analysis) is not analysis:
        st.rerun()
