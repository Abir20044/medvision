import uuid
from typing import Literal, Optional

import cv2
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ..config import MAX_UPLOAD_MB, UPLOADS_DIR
from ..database import get_db
from ..inference import LABELS, ImageError, available_models, get_model, load_xray
from ..models import Analysis, User, utcnow
from ..schemas import AnalysisOut, FeedbackIn, ModelInfo
from ..security import get_current_user

router = APIRouter(tags=["analyses"])


def _out(analysis):
    out = AnalysisOut.model_validate(analysis)
    out.user_name = analysis.user.full_name or analysis.user.username
    return out


def _get_owned(analysis_id, user, db):
    analysis = db.scalar(select(Analysis).options(selectinload(Analysis.user)).where(Analysis.id == analysis_id))
    if analysis is None or (analysis.user_id != user.id and user.role != "admin"):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Analyse introuvable")
    return analysis


@router.get("/models", response_model=list[ModelInfo])
def list_models(user: User = Depends(get_current_user)):
    return [m.info() for m in available_models().values()]


@router.post("/analyses", response_model=AnalysisOut, status_code=status.HTTP_201_CREATED)
async def create_analysis(file: UploadFile = File(...), model: Optional[str] = Form(None),
                          user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    deep = get_model(model)
    if deep is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            f"Modèle « {model} » indisponible" if model else "Aucun modèle installé : lancez scripts/prepare_models.py")
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"Fichier trop volumineux (maximum {MAX_UPLOAD_MB} Mo)")
    try:
        img = load_xray(data)
    except ImageError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e))
    results, ms, extras = await run_in_threadpool(deep.predict, img)
    image_file = f"{uuid.uuid4().hex}.png"
    cv2.imwrite(str(UPLOADS_DIR / image_file), img)
    for suffix, rgb in extras.items():
        cv2.imwrite(str(UPLOADS_DIR / f"{image_file[:-4]}_{suffix}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    analysis = Analysis(user_id=user.id, filename=(file.filename or "radio")[:255], image_file=image_file, mode=deep.mode,
                        model_run=deep.run, model_label=deep.label, results=results, inference_ms=ms)
    db.add(analysis)
    db.commit()
    analysis.user = user
    return _out(analysis)


@router.get("/analyses", response_model=list[AnalysisOut])
def list_analyses(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), all_users: bool = False,
                  q: Optional[str] = Query(None, max_length=100), model_run: Optional[str] = None,
                  feedback: Optional[Literal["aucun", "valide", "corrige"]] = None,
                  user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    query = select(Analysis).options(selectinload(Analysis.user)).order_by(Analysis.created_at.desc(), Analysis.id.desc())
    if not (all_users and user.role == "admin"):
        query = query.where(Analysis.user_id == user.id)
    if q:
        query = query.where(Analysis.filename.ilike(f"%{q}%"))
    if model_run:
        query = query.where(Analysis.model_run == model_run)
    if feedback == "aucun":
        query = query.where(Analysis.feedback_status.is_(None))
    elif feedback:
        query = query.where(Analysis.feedback_status == feedback)
    return [_out(a) for a in db.scalars(query.offset(offset).limit(limit)).all()]


@router.get("/analyses/{analysis_id}", response_model=AnalysisOut)
def get_analysis(analysis_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _out(_get_owned(analysis_id, user, db))


@router.get("/analyses/{analysis_id}/image")
def get_analysis_image(analysis_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    analysis = _get_owned(analysis_id, user, db)
    path = UPLOADS_DIR / analysis.image_file
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image introuvable")
    return FileResponse(path, media_type="image/png")


@router.post("/analyses/{analysis_id}/feedback", response_model=AnalysisOut)
def give_feedback(analysis_id: int, data: FeedbackIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    analysis = _get_owned(analysis_id, user, db)
    unknown = sorted(set(data.labels) - set(LABELS))
    if unknown:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Pathologies inconnues : {', '.join(unknown)}")
    analysis.feedback_status = data.status
    analysis.feedback_labels = [l for l in LABELS if l in data.labels]
    analysis.feedback_comment = data.comment.strip() or None
    analysis.feedback_at = utcnow()
    db.add(analysis)
    db.commit()
    return _out(analysis)


@router.get("/analyses/{analysis_id}/gradcam")
async def get_gradcam(analysis_id: int, label: str = Query(...), user: User = Depends(get_current_user),
                      db: Session = Depends(get_db)):
    analysis = _get_owned(analysis_id, user, db)
    if label not in LABELS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Pathologie inconnue : {label}")
    cache = UPLOADS_DIR / f"{analysis.image_file[:-4]}_{analysis.model_run}_{label}.png"
    if cache.exists():
        return FileResponse(cache, media_type="image/png")
    deep = get_model(analysis.model_run)
    if analysis.mode != "deep":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Grad-CAM n'existe que pour les modèles de deep learning")
    if deep is None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Le modèle {analysis.model_label} n'est plus installé")
    img = cv2.imread(str(UPLOADS_DIR / analysis.image_file), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image introuvable")
    overlay, (x, y) = await run_in_threadpool(deep.gradcam, img, label)
    cv2.circle(overlay, (x, y), 6, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    cv2.imwrite(str(cache), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return Response(cache.read_bytes(), media_type="image/png")


@router.get("/analyses/{analysis_id}/mask")
def get_mask(analysis_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    analysis = _get_owned(analysis_id, user, db)
    path = UPLOADS_DIR / f"{analysis.image_file[:-4]}_mask.png"
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Pas de segmentation pour cette analyse")
    return FileResponse(path, media_type="image/png")
