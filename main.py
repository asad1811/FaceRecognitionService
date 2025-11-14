# main.py
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from PIL import Image
import io
import uuid

from face_pipeline import FacePipeline
from database import EmbeddingDB
from utils import search_embeddings

app = FastAPI(title="Face Recognition Microservice")

pipeline = FacePipeline()
db = EmbeddingDB()


@app.post("/detect")
async def detect_face(file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    faces = pipeline.detect_and_align(img)
    return {"faces_detected": len(faces)}


@app.post("/add_identity")
async def add_identity(name: str = Form(...), file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    aligned_faces = pipeline.detect_and_align(img)
    if not aligned_faces:
        return JSONResponse({"error": "No face detected"}, status_code=400)

    emb = pipeline.embed(aligned_faces[0])
    pid = str(uuid.uuid4())[:8]
    db.add(emb, pid, name)
    return {"status": "success", "person_id": pid, "name": name}


@app.post("/recognize")
async def recognize_face(file: UploadFile = File(...), threshold: float = Form(0.45), topk: int = Form(3)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    aligned_faces = pipeline.detect_and_align(img)
    if not aligned_faces:
        return JSONResponse({"error": "No face detected"}, status_code=400)

    probe_emb = pipeline.embed(aligned_faces[0])
    stored = db.list_all()
    if not stored:
        return JSONResponse({"error": "Database empty"}, status_code=400)

    matches = search_embeddings(probe_emb, stored, threshold, topk)
    return {"matches": matches}


@app.get("/list_identities")
async def list_identities():
    identities = [{"person_id": pid, "name": name} for pid, name, _ in db.list_all()]
    return {"count": len(identities), "identities": identities}

@app.get("/")
def root():
    return {"message": " Face Recognition API is running. Visit /docs for Swagger UI."}
