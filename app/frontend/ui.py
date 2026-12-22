import html
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

import api

LABELS_FR = {
    "Atelectasis": "Atélectasie", "Cardiomegaly": "Cardiomégalie", "Effusion": "Épanchement pleural",
    "Infiltration": "Infiltration", "Mass": "Masse", "Nodule": "Nodule", "Pneumonia": "Pneumonie",
    "Pneumothorax": "Pneumothorax", "Consolidation": "Condensation", "Edema": "Œdème", "Emphysema": "Emphysème",
    "Fibrosis": "Fibrose", "Pleural_Thickening": "Épaississement pleural", "Hernia": "Hernie",
}
LEVELS = {"élevée": "#F87171", "à surveiller": "#FBBF24", "faible": "#475569"}
DISCLAIMER = "Outil d'aide à la décision : les résultats ne remplacent pas l'interprétation d'un radiologue."

CSS = """
<style>
#MainMenu, footer, [data-testid="stDecoration"] {visibility: hidden;}
.block-container {padding-top: 2.2rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.mv-header {display:flex; align-items:center; justify-content:space-between; margin-bottom: 1.2rem;
  padding-bottom: 1rem; border-bottom: 1px solid #1E2A44;}
.mv-header h1 {font-size: 1.7rem; margin: 0; padding: 0; color: #F1F5F9;}
.mv-header p {margin: .25rem 0 0; color: #8A9BB8; font-size: .95rem;}
.mv-tag {font-size: .75rem; color: #38BDF8; border: 1px solid #1E3A5F; background: #0C2440;
  padding: .25rem .6rem; border-radius: 999px; white-space: nowrap;}
.mv-kpis {display:grid; grid-template-columns: repeat(3, 1fr); gap: .75rem; margin: .2rem 0 1rem;}
.mv-kpi {background:#0F1A2E; border:1px solid #1E2A44; border-radius:12px; padding:.8rem 1rem;}
.mv-kpi .v {font-size:1.9rem; font-weight:700; line-height:1.1;}
.mv-kpi .l {font-size:.78rem; color:#8A9BB8; text-transform:uppercase; letter-spacing:.06em;}
.mv-section {font-size:.78rem; color:#8A9BB8; text-transform:uppercase; letter-spacing:.08em; margin:.6rem 0 .4rem;}
.mv-pills {display:flex; flex-wrap:wrap; gap:.4rem; margin-bottom:.6rem;}
.mv-pill {font-size:.85rem; padding:.3rem .7rem; border-radius:999px; border:1px solid; font-weight:500;}
.mv-empty {color:#64748B; font-size:.9rem; margin-bottom:.6rem;}
.mv-meta {display:grid; grid-template-columns: auto 1fr; gap:.25rem .9rem; font-size:.85rem; margin-top:.6rem;}
.mv-meta span:nth-child(odd) {color:#8A9BB8;}
.mv-note {font-size:.8rem; color:#64748B; border-left:3px solid #1E3A5F; padding:.4rem .8rem; margin-top:.8rem;}
.mv-user {display:flex; gap:.7rem; align-items:center; padding:.7rem; border:1px solid #1E2A44; border-radius:12px;
  background:#111B2E; margin:.4rem 0 1rem;}
.mv-avatar {width:38px; height:38px; border-radius:50%; background:#0C2440; color:#38BDF8; display:flex;
  align-items:center; justify-content:center; font-weight:700; border:1px solid #1E3A5F;}
.mv-user .n {font-weight:600; color:#F1F5F9; font-size:.95rem;}
.mv-user .r {font-size:.75rem; color:#38BDF8;}
.mv-brand {display:flex; align-items:center; gap:.5rem; font-size:1.25rem; font-weight:700; color:#F1F5F9;}
.mv-brand small {display:block; font-size:.72rem; font-weight:400; color:#8A9BB8;}
.mv-login-logo {text-align:center; margin: 3rem 0 1.2rem;}
.mv-login-logo .t {font-size:2.1rem; font-weight:800; color:#F1F5F9;}
.mv-login-logo .s {color:#8A9BB8; font-size:.95rem;}
.mv-login-logo .i {font-size:2.6rem;}
[data-testid="stFileUploaderDropzone"] {background:#0F1A2E; border:1px dashed #2A3B5C;}
[data-testid="stExpander"] details {background:#0F1A2E;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def fr(label):
    return LABELS_FR.get(label, label)


def header(title, subtitle="", tag=""):
    tag_html = f'<span class="mv-tag">{html.escape(tag)}</span>' if tag else ""
    st.markdown(f'<div class="mv-header"><div><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>'
                f'{tag_html}</div>', unsafe_allow_html=True)


def brand():
    st.markdown('<div class="mv-brand">🫁 <div>MedVision<small>Aide au diagnostic thoracique</small></div></div>',
                unsafe_allow_html=True)


def user_card(user):
    name = user.get("full_name") or user["username"]
    initials = "".join(p[0] for p in name.split()[:2]).upper() or "?"
    role = "Administrateur" if user["role"] == "admin" else "Médecin"
    st.markdown(f'<div class="mv-user"><div class="mv-avatar">{html.escape(initials)}</div>'
                f'<div><div class="n">{html.escape(name)}</div><div class="r">{role}</div></div></div>',
                unsafe_allow_html=True)


def handle_api_error(error):
    if isinstance(error, api.SessionExpired):
        logout(str(error))
    st.error(str(error))
    st.stop()


def logout(message=None):
    for key in list(st.session_state):
        del st.session_state[key]
    if message:
        st.session_state["login_message"] = message
    st.rerun()


COLUMNS = ["Pathologie", "label", "Probabilité", "Seuil dépistage", "Seuil confirmation", "Suspicion"]
FEATURE_NAMES = {
    "forme_surface": "Surface pulmonaire segmentée", "intensite_moyenne": "Intensité moyenne",
    "intensite_ecart_type": "Écart-type d'intensité", "intensite_entropie": "Entropie d'intensité",
    "asymetrie_moyenne": "Asymétrie gauche / droite", "glcm_contrast_d1": "Contraste (GLCM)",
    "glcm_homogeneity_d1": "Homogénéité (GLCM)", "glcm_correlation_d1": "Corrélation (GLCM)",
    "lbp_p8r1_9": "Motifs non uniformes (LBP)",
}


def predictions_frame(results):
    rows = []
    for r in results["predictions"]:
        level = r.get("level") or ("élevée" if r.get("positive") else "faible")
        rows.append({"Pathologie": fr(r["label"]), "label": r["label"], "Probabilité": r["probability"],
                     "Seuil dépistage": r["threshold"], "Seuil confirmation": r.get("threshold_confirmation", r["threshold"]),
                     "Suspicion": level})
    return pd.DataFrame(rows, columns=COLUMNS)


def kpis(df):
    cards = "".join(f'<div class="mv-kpi"><div class="v" style="color:{color}">{int((df["Suspicion"] == level).sum())}</div>'
                    f'<div class="l">{level}</div></div>' for level, color in LEVELS.items())
    st.markdown(f'<div class="mv-kpis">{cards}</div>', unsafe_allow_html=True)


def pills(df, level, title):
    names = df[df["Suspicion"] == level]
    color = LEVELS[level]
    st.markdown(f'<div class="mv-section">{title}</div>', unsafe_allow_html=True)
    if names.empty:
        st.markdown('<div class="mv-empty">Aucune</div>', unsafe_allow_html=True)
        return
    items = "".join(f'<span class="mv-pill" style="color:{color}; border-color:{color}55; background:{color}14">'
                    f'{html.escape(r.Pathologie)} · {r.Probabilité:.0%}</span>' for r in names.itertuples())
    st.markdown(f'<div class="mv-pills">{items}</div>', unsafe_allow_html=True)


def probability_chart(df):
    order = df.sort_values("Probabilité", ascending=False)["Pathologie"].tolist()
    peak = float(df[["Probabilité", "Seuil dépistage", "Seuil confirmation"]].to_numpy().max())
    x_max = min(1.0, max(0.1, round(peak * 1.15 + 0.049, 1)))
    base = alt.Chart(df).encode(y=alt.Y("Pathologie:N", sort=order, title=None))
    bars = base.mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X("Probabilité:Q", scale=alt.Scale(domain=[0, x_max]), axis=alt.Axis(format="%", title=None, tickCount=5)),
        color=alt.Color("Suspicion:N", scale=alt.Scale(domain=list(LEVELS), range=list(LEVELS.values())), legend=None),
        tooltip=["Pathologie", alt.Tooltip("Probabilité:Q", format=".1%"),
                 alt.Tooltip("Seuil dépistage:Q", format=".1%"), alt.Tooltip("Seuil confirmation:Q", format=".1%"),
                 "Suspicion"])
    screening = base.mark_tick(color="#CBD5E1", thickness=2, size=20).encode(x="Seuil dépistage:Q")
    confirmation = base.mark_tick(color="#38BDF8", thickness=2, size=20).encode(x="Seuil confirmation:Q")
    return ((bars + screening + confirmation).properties(height=28 * len(df))
            .configure(background="transparent", font="sans-serif")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#CBD5E1", gridColor="#1A2640", domainColor="#1E2A44", tickColor="#1E2A44",
                            labelFontSize=12, labelLimit=180))


@st.cache_data(show_spinner=False, max_entries=200)
def _gradcam(token, analysis_id, label):
    return api.gradcam(analysis_id, label)


def gradcam_view(analysis, df):
    order = df.sort_values("Probabilité", ascending=False)
    label = st.selectbox("Pathologie à expliquer", order["label"].tolist(), format_func=fr,
                         key=f"cam_label_{analysis['id']}")
    try:
        with st.spinner("Calcul de la carte..."):
            image = _gradcam(st.session_state.get("token"), analysis["id"], label)
    except api.ApiError as e:
        handle_api_error(e)
    st.image(image, width="stretch")
    proba = float(order.set_index("label").loc[label, "Probabilité"])
    st.markdown(f'<div class="mv-note">Zones rouges : régions qui ont le plus augmenté la probabilité de '
                f'« {html.escape(fr(label))} » ({proba:.0%}). Cercle blanc : point le plus influent. '
                'Une carte montre où le modèle a regardé, pas où se trouve forcément la lésion.</div>',
                unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=200)
def _mask(token, analysis_id):
    return api.mask(analysis_id)


def meta_block(analysis):
    created = analysis["created_at"]
    try:
        created = datetime.fromisoformat(created.replace("Z", "+00:00")).strftime("%d/%m/%Y %H:%M")
    except ValueError:
        pass
    meta = {"Fichier": analysis["filename"], "Analyse": f"n° {analysis['id']}", "Date": created,
            "Modèle": analysis["model_label"], "Temps de calcul": f"{analysis['inference_ms']} ms"}
    st.markdown('<div class="mv-meta">' + "".join(f"<span>{k}</span><span>{html.escape(str(v))}</span>"
                                                  for k, v in meta.items()) + "</div>", unsafe_allow_html=True)


def verdict_card(r, compact=False):
    anomaly = r["verdict"] == "anomalie"
    color = LEVELS["élevée"] if anomaly else "#34D399"
    title = "Anomalie suspectée" if anomaly else "Aucune anomalie détectée"
    size = "1.25rem" if compact else "1.6rem"
    st.markdown(f'<div class="mv-kpi" style="border-color:{color}66"><div class="v" style="color:{color}; font-size:{size}">'
                f'{title}</div><div class="l">probabilité calibrée {r["probability"]:.0%} · seuil {r["threshold"]:.0%}</div></div>',
                unsafe_allow_html=True)


def show_classical(analysis, image_bytes=None):
    r = analysis["results"]
    left, right = st.columns([5, 7], gap="large")
    with left:
        with st.container(border=True):
            tab_xray, tab_mask = st.tabs(["Radiographie", "Segmentation CLAHE + Otsu"])
            with tab_xray:
                if image_bytes:
                    st.image(image_bytes, width="stretch")
            with tab_mask:
                try:
                    st.image(_mask(st.session_state.get("token"), analysis["id"]), width="stretch")
                except api.ApiError as e:
                    st.info(str(e))
                st.markdown('<div class="mv-note">Image après égalisation adaptative (CLAHE) ; en bleu, la zone '
                            'pulmonaire segmentée par seuillage d\'Otsu, où sont calculées les caractéristiques.</div>',
                            unsafe_allow_html=True)
            meta_block(analysis)
    with right:
        with st.container(border=True):
            st.markdown('<div class="mv-section">Verdict de l\'approche classique</div>', unsafe_allow_html=True)
            verdict_card(r)
            if r.get("segmentation_failed"):
                st.warning("La segmentation d'Otsu a échoué : les caractéristiques ont été calculées sur une zone centrale.")
            v = r.get("validation", {})
            st.markdown(f'<div class="mv-note">Chaîne : CLAHE → segmentation d\'Otsu → 50 caractéristiques de forme, '
                        f'd\'intensité et de texture (GLCM, LBP) → {html.escape(analysis["model_label"])}. '
                        f'Sur la validation : AUC {v.get("auc_val", 0):.3f}, sensibilité {v.get("sensibilite", 0):.0%}, '
                        f'spécificité {v.get("specificite", 0):.0%}. Cette approche indique s\'il y a une anomalie, '
                        'pas de quelle pathologie il s\'agit.</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="mv-section">Caractéristiques mesurées dans les poumons</div>', unsafe_allow_html=True)
            rows = []
            for key, value in r.get("features", {}).items():
                ref = r["reference"].get(key, {})
                closer = "pathologique" if abs(value - ref.get("pathologique", value)) < abs(value - ref.get("sain", value)) else "sain"
                rows.append({"Caractéristique": FEATURE_NAMES.get(key, key), "Cette radio": round(value, 3),
                             "Médiane radios saines": round(ref.get("sain", float("nan")), 3),
                             "Médiane radios pathologiques": round(ref.get("pathologique", float("nan")), 3),
                             "Plus proche de": closer})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown(f'<div class="mv-note">⚕️ {DISCLAIMER}</div>', unsafe_allow_html=True)


def show_results(analysis, image_bytes=None):
    if analysis.get("mode") == "classique":
        show_classical(analysis, image_bytes)
        return
    df = predictions_frame(analysis["results"])
    left, right = st.columns([5, 7], gap="large")
    with left:
        with st.container(border=True):
            tab_xray, tab_cam = st.tabs(["Radiographie", "Carte Grad-CAM"])
            with tab_xray:
                if image_bytes:
                    st.image(image_bytes, width="stretch")
            with tab_cam:
                gradcam_view(analysis, df)
            meta_block(analysis)
    with right:
        with st.container(border=True):
            st.markdown('<div class="mv-section">Synthèse</div>', unsafe_allow_html=True)
            kpis(df)
            pills(df, "élevée", "Suspicion élevée")
            pills(df, "à surveiller", "À surveiller")
        with st.container(border=True):
            st.markdown('<div class="mv-section">Probabilités par pathologie</div>', unsafe_allow_html=True)
            st.altair_chart(probability_chart(df), width="stretch", theme=None)
            calibrated = analysis["results"].get("calibrated", False)
            st.markdown('<div class="mv-note">'
                        + ("Probabilités calibrées sur la validation : un pourcentage correspond à la fréquence réelle "
                           "de la pathologie chez les radios ayant ce score. " if calibrated else "")
                        + 'Trait gris : seuil « à surveiller » (dépistage, au moins 5 %) · Trait bleu : seuil '
                          '« suspicion élevée » (spécificité ≥ 97 %, au moins 20 %).</div>', unsafe_allow_html=True)
    with st.expander("Détail des 14 pathologies"):
        table = df.drop(columns=["label"]).copy()
        for col in ["Probabilité", "Seuil dépistage", "Seuil confirmation"]:
            table[col] = table[col].map(lambda v: f"{v:.1%}")
        st.dataframe(table, hide_index=True, width="stretch")
    st.markdown(f'<div class="mv-note">⚕️ {DISCLAIMER}</div>', unsafe_allow_html=True)


FEEDBACK_LABELS = {"valide": "Résultat validé", "corrige": "Résultat corrigé"}


def suspected(analysis):
    df = predictions_frame(analysis["results"])
    return df[df["Suspicion"].isin(["élevée", "à surveiller"])]["label"].tolist()


def feedback_form(analysis):
    st.write("")
    with st.container(border=True):
        st.markdown('<div class="mv-section">Avis du médecin</div>', unsafe_allow_html=True)
        current = analysis.get("feedback_status")
        if current:
            labels = ", ".join(fr(l) for l in analysis.get("feedback_labels") or []) or "aucune pathologie"
            when = analysis.get("feedback_at", "")[:16].replace("T", " ")
            st.markdown(f'<div class="mv-pills"><span class="mv-pill" style="color:#34D399; border-color:#34D39955; '
                        f'background:#34D39914">{FEEDBACK_LABELS[current]} · {when}</span></div>', unsafe_allow_html=True)
            st.markdown(f"**Pathologies retenues** : {html.escape(labels)}")
            if analysis.get("feedback_comment"):
                st.markdown(f"**Commentaire** : {html.escape(analysis['feedback_comment'])}")
            if not st.toggle("Modifier mon avis", key=f"edit_fb_{analysis['id']}"):
                return analysis
        with st.form(f"feedback_{analysis['id']}", border=False):
            choice = st.radio("Votre avis sur ce résultat", ["valide", "corrige"], format_func=FEEDBACK_LABELS.get,
                              index=0 if current != "corrige" else 1, horizontal=True)
            default = analysis.get("feedback_labels") if current else suspected(analysis)
            labels = st.multiselect("Pathologies réellement présentes selon vous", list(LABELS_FR), default=default,
                                    format_func=fr, placeholder="Aucune (radio normale)")
            comment = st.text_area("Commentaire (facultatif)", value=analysis.get("feedback_comment") or "", max_chars=2000)
            if st.form_submit_button("Enregistrer mon avis", type="primary", icon=":material/check:"):
                try:
                    updated = api.send_feedback(analysis["id"], choice, labels, comment)
                    st.toast("Avis enregistré", icon="✅")
                    return updated
                except api.ApiError as e:
                    handle_api_error(e)
    return analysis
