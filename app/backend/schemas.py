from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["medecin", "admin"]


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[a-zA-Z0-9_.-]+$")
    full_name: str = Field(default="", max_length=120)
    password: str = Field(min_length=8, max_length=128)
    role: Role = "medecin"


class UserUpdate(BaseModel):
    full_name: Optional[str] = Field(default=None, max_length=120)
    role: Optional[Role] = None
    is_active: Optional[bool] = None


class PasswordChange(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=128)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    username: str
    full_name: str
    role: Role
    is_active: bool
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class Prediction(BaseModel):
    label: str
    probability: float
    threshold: float
    positive: bool


class ModelInfo(BaseModel):
    run: str
    label: str
    family: str
    default: bool
    thresholds_from_validation: bool


FeedbackStatus = Literal["valide", "corrige"]


class FeedbackIn(BaseModel):
    status: FeedbackStatus
    labels: list[str] = Field(default_factory=list)
    comment: str = Field(default="", max_length=2000)


class AnalysisOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    user_id: int
    user_name: str = ""
    created_at: datetime
    filename: str
    mode: str
    model_run: str
    model_label: str
    results: dict
    inference_ms: int
    feedback_status: Optional[str] = None
    feedback_labels: Optional[list] = None
    feedback_comment: Optional[str] = None
    feedback_at: Optional[datetime] = None
