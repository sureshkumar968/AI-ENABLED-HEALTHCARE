
import numpy as np
import onnxruntime as ort
import time, os
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

app = FastAPI(title="ECG XAI Inference API")
CLASSES = ["N", "S", "V", "F", "Q"]
# change these two lines:
sess      = ort.InferenceSession("models/ecg_classifier_int8.onnx")
mean_shap = np.load("results/mean_shap.npy")
class ECGInput(BaseModel):
    ecg_signal: List[float]
    patient_id: str = "anonymous"

@app.get("/health")
def health():
    return {"status": "ok", "model": "ecg_int8_onnx", "classes": CLASSES}

@app.post("/predict")
def predict(data: ECGInput):
    sig = np.array(data.ecg_signal, dtype=np.float32)
    if len(sig) != 187:
        return {"error": f"Expected 187 samples, got {len(sig)}"}

    # Normalize
    mn, mx = sig.min(), sig.max()
    if mx > mn: sig = 2*(sig - mn)/(mx - mn) - 1
    x = sig.reshape(1, 1, 187)

    t0 = time.perf_counter()
    logits = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    lat_ms = (time.perf_counter() - t0) * 1000

    probs     = np.exp(logits) / np.exp(logits).sum()
    pred_cls  = int(np.argmax(probs))
    top10_idx = np.argsort(mean_shap)[-10:][::-1].tolist()
    top10_val = mean_shap[top10_idx].tolist()

    return {
        "patient_id"        : data.patient_id,
        "arrhythmia_class"  : CLASSES[pred_cls],
        "confidence"        : round(float(probs[pred_cls]), 4),
        "all_class_probs"   : {c: round(float(p),4) for c,p in zip(CLASSES, probs)},
        "top10_shap_indices": top10_idx,
        "top10_shap_values" : [round(v,6) for v in top10_val],
        "inference_latency_ms": round(lat_ms, 3)
    }
