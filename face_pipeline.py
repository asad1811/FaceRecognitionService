# face_pipeline.py
import numpy as np
from PIL import Image
from ultralytics import YOLO
import insightface
from insightface.utils import face_align


class FacePipeline:
    def __init__(self, yolo_weights="yolov8n-face.pt", conf=0.35, embed_model="buffalo_l"):
        self.detector = YOLO(yolo_weights)
        self.conf = conf
        self.embed_model = insightface.model_zoo.get_model(embed_model)
        self.embed_model.prepare(ctx_id=-1)
        from insightface.app import FaceAnalysis
        self.fa = FaceAnalysis()
        self.fa.prepare(ctx_id=-1, det_size=(640, 640))

    def detect_and_align(self, pil_img: Image.Image):
        img_np = np.array(pil_img.convert("RGB"))
        faces = self.fa.get(img_np)
        aligned_faces = []
        for f in faces:
            if hasattr(f, "kps"):
                aligned = face_align.norm_crop(img_np, f.kps, image_size=112)
                aligned_faces.append(Image.fromarray(aligned))
        return aligned_faces

    def embed(self, pil_face: Image.Image):
        img_np = np.array(pil_face.convert("RGB"))
        emb = self.embed_model.get_feat(img_np).astype(np.float32)
        emb = emb.flatten()
        emb /= (np.linalg.norm(emb) + 1e-12)
        return emb
