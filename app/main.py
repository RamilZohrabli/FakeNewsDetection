from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import pandas as pd
import torch
from fastapi import FastAPI, Depends, Header, HTTPException, UploadFile, File, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

from model_definitions import MODEL_REGISTRY
from utils.vocab import Vocab, WhitespaceTokenizer, pad_sequences
from utils.dataset import compose_record_text
from utils.constants import IDX_TO_LABEL, LABEL_TO_IDX

APP_TITLE = "Fake News Detection API"
DESCRIPTION = "Endpoints: /infer, /infer_csv, /reload_model, /validate"

app = FastAPI(title=APP_TITLE, description=DESCRIPTION)

# -----------------------------
# Security (API Key via header)
# -----------------------------
API_KEY_ENV = os.getenv("API_KEY", "")


def api_key_guard(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")):
    if API_KEY_ENV:
        if x_api_key is None or x_api_key != API_KEY_ENV:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
    # If no API_KEY configured, allow requests (useful for local dev)
    return True


# -----------------------------
# Model service
# -----------------------------
class ModelService:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.vocab: Optional[Vocab] = None
        self.tokenizer = WhitespaceTokenizer()
        self.max_len: int = 256
        self.text_fields: List[str] = ["title", "text"]
        self.model_name: str = "bilstm"

    def _rebuild_vocab(self, vocab_info: dict) -> Vocab:
        v = Vocab(max_size=vocab_info.get("max_size", 20000), min_freq=vocab_info.get("min_freq", 1))
        v.token_to_idx = vocab_info["token_to_idx"]
        v.idx_to_token = vocab_info["idx_to_token"]
        v._frozen = True
        return v

    def reload(self, path: Path = Path("models/best.pt")) -> dict:
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        chk = torch.load(path, map_location=self.device)

        # Prefer reconstructing model from registry for safety
        self.model_name = chk.get("model_name", "bilstm")
        model_cfg = chk.get("model_config", {})
        vocab_info = chk["vocab"]
        train_cfg = chk.get("train_config", {})

        self.vocab = self._rebuild_vocab(vocab_info)
        self.max_len = int(train_cfg.get("max_len", 256))
        self.text_fields = list(train_cfg.get("text_fields", ["title", "text"]))

        model_cls = MODEL_REGISTRY[self.model_name]
        model = model_cls(vocab_size=len(self.vocab), num_classes=2, **model_cfg)

        # Load state_dict if present, else try to use embedded model
        if "state_dict" in chk:
            model.load_state_dict(chk["state_dict"]) 
        elif "model" in chk:
            try:
                saved_model = chk["model"]
                # In case entire module was saved, copy state_dict to the new instance
                model.load_state_dict(saved_model.state_dict())
            except Exception:
                # Fall back to using the saved model object directly
                model = chk["model"]

        self.model = model.to(self.device).eval()
        return {
            "status": "ok",
            "device": str(self.device),
            "model_name": self.model_name,
            "vocab_size": len(self.vocab),
            "max_len": self.max_len,
        }

    def _encode_batch(self, texts: List[str]) -> torch.Tensor:
        assert self.vocab is not None
        ids = [self.vocab.encode(t, self.tokenizer) for t in texts]
        lengths = torch.tensor([min(len(x), self.max_len) for x in ids], dtype=torch.long)
        x = pad_sequences(ids, max_len=self.max_len)
        return x, lengths

    @torch.no_grad()
    def predict_texts(self, records: List[dict]) -> List[dict]:
        if self.model is None or self.vocab is None:
            raise RuntimeError("Model not loaded. Call /reload_model first.")

        # Compose text using the same helper as training
        texts = [compose_record_text(pd.Series(r), self.text_fields) for r in records]
        x, lengths = self._encode_batch(texts)
        x = x.to(self.device)
        lengths = lengths.to(self.device)
        logits = self.model(x, lengths)
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1).tolist()
        # Optionally return probabilities
        results = []
        for i, p in enumerate(preds):
            label = IDX_TO_LABEL.get(p, str(p))
            results.append({
                "label": label,
                "label_idx": p,
                "prob_fake": float(probs[i, LABEL_TO_IDX["fake"]].item()),
                "prob_real": float(probs[i, LABEL_TO_IDX["real"]].item()),
            })
        return results


service = ModelService()


# -----------------------------
# Schemas
# -----------------------------
class InferRequest(BaseModel):
    title: Optional[str] = ""
    text: Optional[str] = ""


class InferResponse(BaseModel):
    label: str
    label_idx: int
    prob_fake: float
    prob_real: float


# -----------------------------
# Endpoints
# -----------------------------
@app.on_event("startup")
async def startup_event():
    # Try to load a model automatically if present
    try:
        if Path("models/best.pt").exists():
            service.reload(Path("models/best.pt"))
    except Exception:
        # Silent startup; users can call /reload_model
        pass


@app.post("/reload_model")
async def reload_model(_: bool = Depends(api_key_guard)):
    try:
        info = service.reload(Path("models/best.pt"))
        return JSONResponse(content={"status": "ok", **info})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/infer", response_model=InferResponse)
async def infer(req: InferRequest, _: bool = Depends(api_key_guard)):
    record = {"title": req.title or "", "text": req.text or ""}
    results = service.predict_texts([record])
    return results[0]


@app.post("/infer_csv")
async def infer_csv(
    file: UploadFile = File(...),
    only_prediction: bool = Query(default=True),
    _: bool = Depends(api_key_guard),
):
    try:
        # Try standard CSV read with lenient parsing
        df = pd.read_csv(file.file)
    except Exception:
        file.file.seek(0)
        df = pd.read_csv(file.file, sep=None, engine="python")

    # Ensure required columns
    if "text" not in df.columns:
        raise HTTPException(status_code=400, detail="CSV must contain 'text' column")
    if "title" not in df.columns:
        df["title"] = ""

    records = df[["title", "text"]].fillna("").to_dict(orient="records")
    results = service.predict_texts(records)

    if only_prediction:
        out = pd.DataFrame({"prediction": [r["label"] for r in results]})
    else:
        out = pd.DataFrame(results)

    return JSONResponse(content=out.to_dict(orient="list"))


@app.post("/validate")
async def validate(_: bool = Depends(api_key_guard)):
    # Evaluate on local validation.csv if present
    val_path = Path("data/validation.csv")
    if not val_path.exists():
        raise HTTPException(status_code=404, detail="data/validation.csv not found")

    df = pd.read_csv(val_path)
    if "text" not in df.columns:
        raise HTTPException(status_code=400, detail="validation.csv must contain 'text'")
    if "title" not in df.columns:
        df["title"] = ""
    if "label" not in df.columns:
        raise HTTPException(status_code=400, detail="validation.csv must contain 'label'")

    records = df[["title", "text"]].fillna("").to_dict(orient="records")
    results = service.predict_texts(records)
    y_true = df["label"].map(LABEL_TO_IDX).tolist()
    y_pred = [r["label_idx"] for r in results]

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro"),
        "recall": recall_score(y_true, y_pred, average="macro"),
        "f1": f1_score(y_true, y_pred, average="macro"),
    }
    return JSONResponse(content={"status": "ok", **metrics})
