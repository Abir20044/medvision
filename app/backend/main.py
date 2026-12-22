from contextlib import asynccontextmanager

from fastapi import FastAPI

from .database import Base, engine
from .routers import analyses, auth, users


@asynccontextmanager
async def lifespan(app):
    Base.metadata.create_all(engine)
    yield


app = FastAPI(title="MedVision API", version="0.2.0", lifespan=lifespan,
              description="Aide au diagnostic sur radiographies thoraciques – authentification, comptes et analyses")
app.include_router(auth.router)
app.include_router(users.router)
app.include_router(analyses.router)


@app.get("/health", tags=["système"])
def health():
    return {"status": "ok"}
