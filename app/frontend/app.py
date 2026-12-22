import streamlit as st

import api
import ui

st.set_page_config(page_title="MedVision", page_icon="🫁", layout="wide")
ui.inject_css()


def login_page():
    _, center, _ = st.columns([1, 1.1, 1])
    with center:
        st.markdown('<div class="mv-login-logo"><div class="i">🫁</div><div class="t">MedVision</div>'
                    '<div class="s">Aide au diagnostic sur radiographies thoraciques</div></div>', unsafe_allow_html=True)
        if "login_message" in st.session_state:
            st.info(st.session_state.pop("login_message"))
        try:
            first_run = api.setup_required()
        except api.ApiError as e:
            st.error(str(e))
            st.stop()
        with st.container(border=True):
            if first_run:
                st.markdown("**Créer le compte administrateur**")
                with st.form("setup", border=False):
                    username = st.text_input("Identifiant")
                    full_name = st.text_input("Nom complet")
                    password = st.text_input("Mot de passe (8 caractères minimum)", type="password")
                    if st.form_submit_button("Créer le compte", type="primary", width="stretch"):
                        try:
                            api.create_first_admin(username, full_name, password)
                            st.session_state["login_message"] = "Compte créé, vous pouvez vous connecter."
                            st.rerun()
                        except api.ApiError as e:
                            st.error(str(e))
                return
            st.markdown("**Connexion**")
            with st.form("login", border=False):
                username = st.text_input("Identifiant")
                password = st.text_input("Mot de passe", type="password")
                if st.form_submit_button("Se connecter", type="primary", width="stretch"):
                    try:
                        data = api.login(username, password)
                        st.session_state["token"] = data["access_token"]
                        st.session_state["user"] = data["user"]
                        st.rerun()
                    except api.ApiError as e:
                        st.error(str(e))
        st.caption("Accès réservé au personnel médical autorisé.")


if "token" not in st.session_state:
    login_page()
    st.stop()

pages = [st.Page("views/analyse.py", title="Analyse", icon=":material/radiology:", default=True),
         st.Page("views/comparaison.py", title="Comparaison", icon=":material/compare:"),
         st.Page("views/historique.py", title="Historique", icon=":material/history:")]
navigation = st.navigation(pages, position="hidden")

with st.sidebar:
    ui.brand()
    ui.user_card(st.session_state["user"])
    for page in pages:
        st.page_link(page)
    st.divider()
    if st.button("Se déconnecter", icon=":material/logout:", width="stretch"):
        ui.logout("Vous êtes déconnecté.")

navigation.run()
