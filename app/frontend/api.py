import os

import requests
import streamlit as st

API_URL = os.getenv("MEDVISION_API_URL", "http://127.0.0.1:8100").rstrip("/")


class ApiError(Exception):
    pass


class SessionExpired(ApiError):
    pass


def _detail(response):
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if isinstance(detail, list):
        detail = " ; ".join(f"{'.'.join(str(x) for x in d.get('loc', [])[1:])} : {d.get('msg')}" for d in detail)
    return str(detail)


def _request(method, path, auth=True, timeout=120, **kwargs):
    headers = {}
    if auth:
        token = st.session_state.get("token")
        if not token:
            raise SessionExpired("Non connecté")
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = requests.request(method, f"{API_URL}{path}", headers=headers, timeout=timeout, **kwargs)
    except requests.ConnectionError:
        raise ApiError(f"Le backend ne répond pas sur {API_URL}. Lancez : uvicorn app.backend.main:app --reload --port 8100")
    if response.status_code == 401 and auth:
        raise SessionExpired("Session expirée, reconnectez-vous")
    if not response.ok:
        raise ApiError(_detail(response))
    return response


def setup_required():
    return _request("GET", "/auth/setup", auth=False).json()["premier_compte_requis"]


def create_first_admin(username, full_name, password):
    return _request("POST", "/auth/setup", auth=False,
                    json={"username": username, "full_name": full_name, "password": password}).json()


def login(username, password):
    return _request("POST", "/auth/login", auth=False, data={"username": username, "password": password}).json()


def models():
    return _request("GET", "/models").json()


def analyze(filename, data, mimetype, model=None):
    form = {"model": model} if model else {}
    return _request("POST", "/analyses", files={"file": (filename, data, mimetype)}, data=form, timeout=300).json()


def analyses(limit=50, offset=0, all_users=False):
    return _request("GET", "/analyses", params={"limit": limit, "offset": offset, "all_users": all_users}).json()


def analysis_image(analysis_id):
    return _request("GET", f"/analyses/{analysis_id}/image").content


def analysis(analysis_id):
    return _request("GET", f"/analyses/{analysis_id}").json()


def search_analyses(limit=200, all_users=False, q=None, model_run=None, feedback=None):
    params = {"limit": limit, "all_users": all_users}
    params.update({k: v for k, v in {"q": q, "model_run": model_run, "feedback": feedback}.items() if v})
    return _request("GET", "/analyses", params=params).json()


def send_feedback(analysis_id, status, labels, comment):
    return _request("POST", f"/analyses/{analysis_id}/feedback",
                    json={"status": status, "labels": labels, "comment": comment}).json()


def gradcam(analysis_id, label):
    return _request("GET", f"/analyses/{analysis_id}/gradcam", params={"label": label}).content


def mask(analysis_id):
    return _request("GET", f"/analyses/{analysis_id}/mask").content
