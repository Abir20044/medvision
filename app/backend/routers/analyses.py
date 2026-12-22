import uuid
from typing import Optional

import cv2
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import MAX_UPLOAD_MB, UPLOADS_DIR
from ..database import get_db
from ..inference import ImageError, available_models, get_model, load_xray
from ..models import Analysis, User
from ..schemas import AnalysisOut, ModelInfo
from ..security import get_current_user

router = APIRouter(tags=["analyses"])


def _get_owned(analysis_id, user, db):
    analysis = db.get(Analysis, analysis_id)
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
    results, ms = await run_in_threadpool(deep.predict, img)
    image_file = f"{uuid.uuid4().hex}.png"
    cv2.imwrite(str(UPLOADS_DIR / image_file), img)
    analysis = Analysis(user_id=user.id, filename=(file.filename or "radio")[:255], image_file=image_file, mode="deep",
                        model_run=deep.run, model_label=deep.label, results=results, inference_ms=ms)
    db.add(analysis)
    db.commit()
    return analysis


@router.get("/analyses", response_model=list[AnalysisOut])
def list_analyses(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), all_users: bool = False,
                  user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    query = select(Analysis).order_by(Analysis.created_at.desc(), Analysis.id.desc())
    if not (all_users and user.role == "admin"):
        query = query.where(Analysis.user_id == user.id)
    return db.scalars(query.offset(offset).limit(limit)).all()


@router.get("/analyses/{analysis_id}", response_model=AnalysisOut)
def get_analysis(analysis_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _get_owned(analysis_id, user, db)


@router.get("/analyses/{analysis_id}/image")
def get_analysis_image(analysis_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    analysis = _get_owned(analysis_id, user, db)
    path = UPLOADS_DIR / analysis.image_file
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image introuvable")
    return FileResponse(path, media_type="image/png")
