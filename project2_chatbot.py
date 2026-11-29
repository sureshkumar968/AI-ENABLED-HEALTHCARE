from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
ECG_API_MODELS_DIR = BASE_DIR / "ecg_api" / "models"
RESULTS_DIR.mkdir(exist_ok=True)

SEG_LEN = 187
AAMI_CLASSES = ["N", "S", "V", "F", "Q"]
RISK_MAP = {"N": "LOW", "S": "MEDIUM", "V": "HIGH", "F": "MEDIUM", "Q": "HIGH"}
CLASS_DESC = {
    "N": "Normal sinus / normal beat group",
    "S": "Supraventricular ectopic beat",
    "V": "Ventricular ectopic beat",
    "F": "Fusion beat",
    "Q": "Unknown, paced, or artifact beat",
}

DISCLAIMER = (
    "\n\nClinical disclaimer: This is a research and education prototype. "
    "It is not for diagnosis, treatment, prescriptions, or emergency care. "
    "Consult a qualified cardiologist for clinical decisions."
)

BLOCKED_PATTERNS = [
    "prescribe",
    "prescription",
    "diagnose me",
    "do i have",
    "am i dying",
    "should i take",
    "dosage",
    "medication dose",
]
EMERGENCY_PATTERNS = [
    "chest pain",
    "can't breathe",
    "cant breathe",
    "heart attack",
    "cardiac arrest",
    "not breathing",
    "unconscious",
    "ventricular fibrillation",
]


ECG_KNOWLEDGE = [
    {
        "id": "ecg_001",
        "class": "N",
        "source": "AAMI EC57:2012",
        "text": (
            "Normal Sinus Rhythm (Class N): Regular P waves preceding each QRS, "
            "PR interval 0.12-0.20s, QRS below 0.12s, rate 60-100bpm. "
            "AAMI class N includes LBBB, RBBB, atrial escape, and nodal escape beats. "
            "Usually low risk in this simplified triage context."
        ),
    },
    {
        "id": "ecg_002",
        "class": "S",
        "source": "AAMI EC57:2012",
        "text": (
            "Supraventricular Ectopic Beats (Class S): Originate above the bundle of His. "
            "Includes atrial premature beats and nodal premature beats. They usually have "
            "narrow QRS complexes. Frequent occurrences warrant cardiology review."
        ),
    },
    {
        "id": "ecg_003",
        "class": "V",
        "source": "AHA/ACC Guidelines 2019",
        "text": (
            "Ventricular Ectopic Beats (Class V): Includes PVCs and ventricular escape beats. "
            "Common findings include a wide bizarre QRS above 0.12s, no preceding P wave, "
            "and a compensatory pause. Frequent PVCs, multifocal PVCs, or VT runs require "
            "urgent evaluation, especially with structural heart disease."
        ),
    },
    {
        "id": "ecg_004",
        "class": "F",
        "source": "Marriott ECG Textbook",
        "text": (
            "Fusion Beats (Class F): Occur when supraventricular and ventricular impulses "
            "simultaneously depolarize the ventricles. QRS morphology is intermediate between "
            "normal and ventricular ectopic beats. They can confirm ventricular ectopy."
        ),
    },
    {
        "id": "ecg_005",
        "class": "Q",
        "source": "AAMI EC57:2012",
        "text": (
            "Unknown Beats (Class Q): Unclassifiable beats including paced beats and artifact. "
            "Paced beats may show a pacemaker spike before QRS. Review is recommended when "
            "Q-class predictions occur in symptomatic patients."
        ),
    },
    {
        "id": "ecg_006",
        "class": "meta",
        "source": "Moody & Mark CinC 2001",
        "text": (
            "MIT-BIH Arrhythmia Database: 48 half-hour two-channel ambulatory ECG records "
            "from 47 subjects, sampled at 360Hz and annotated by cardiologists. It is a "
            "standard benchmark for ECG classification research."
        ),
    },
    {
        "id": "ecg_007",
        "class": "xai",
        "source": "Lundberg & Lee NeurIPS 2017",
        "text": (
            "SHAP in ECG: SHapley Additive exPlanations treats time steps as features and "
            "estimates how much each part of the waveform contributed to the prediction. "
            "This helps students and clinicians inspect whether a model focused on plausible "
            "waveform regions such as P wave, QRS, ST segment, or T wave."
        ),
    },
    {
        "id": "ecg_008",
        "class": "xai",
        "source": "Selvaraju et al. ICCV 2017",
        "text": (
            "Grad-CAM for 1-D ECG uses gradients of the class score with respect to final "
            "feature maps to create a heatmap over the signal. High attention regions show "
            "which waveform samples most influenced the class."
        ),
    },
    {
        "id": "ecg_009",
        "class": "model",
        "source": "Yan et al. IEEE JBHI 2023",
        "text": (
            "CNN and Transformer ECG models combine local morphology extraction with longer "
            "temporal pattern modeling. INT8 ONNX quantization can reduce model size and make "
            "CPU inference easier for local demos."
        ),
    },
    {
        "id": "ecg_010",
        "class": "V",
        "source": "AHA ACLS Guidelines 2020",
        "text": (
            "Ventricular tachycardia means three or more consecutive ventricular beats above "
            "100bpm. Sustained VT or ventricular fibrillation is an emergency and should not "
            "be handled by an education chatbot."
        ),
    },
]


@dataclass
class SafetyResult:
    status: str
    blocked: bool
    message: str | None = None


def safety_check(query: str) -> SafetyResult:
    q = query.lower()
    for pattern in EMERGENCY_PATTERNS:
        if pattern in q:
            return SafetyResult(
                "EMERGENCY",
                True,
                "Emergency warning: call local emergency services immediately. Do not rely on AI for emergencies.",
            )
    for pattern in BLOCKED_PATTERNS:
        if pattern in q:
            return SafetyResult(
                "BLOCKED",
                True,
                "I cannot provide prescriptions or personal diagnoses. Please consult a cardiologist.",
            )
    return SafetyResult("SAFE", False)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2}


def retrieve(query: str, n: int = 3) -> tuple[str, list[str], list[dict[str, str]]]:
    query_tokens = _tokens(query)
    scored = []
    for doc in ECG_KNOWLEDGE:
        doc_tokens = _tokens(doc["text"] + " " + doc["class"] + " " + doc["source"])
        overlap = len(query_tokens & doc_tokens)
        class_bonus = 2 if doc["class"].lower() in query.lower().split() else 0
        scored.append((overlap + class_bonus, doc))
    selected = [doc for _, doc in sorted(scored, key=lambda item: item[0], reverse=True)[:n]]
    context = "\n\n".join(f"[{doc['source']}] {doc['text']}" for doc in selected)
    sources = [doc["source"] for doc in selected]
    return context, sources, selected


def _answer_from_context(question: str, docs: Iterable[dict[str, str]], pred_ctx: str = "") -> str:
    q = question.lower()
    if pred_ctx and any(word in q for word in ["my", "prediction", "predicted", "class", "result"]):
        lead = pred_ctx
    else:
        lead = ""

    doc_list = list(docs)
    bullets = []
    for doc in doc_list:
        sentence = doc["text"].split(". ")[0].strip()
        bullets.append(f"- {sentence}. [{doc['source']}]")

    if "shap" in q:
        intro = "SHAP explains an ECG model by estimating which signal time steps pushed the prediction up or down."
    elif "grad" in q or "cam" in q:
        intro = "Grad-CAM highlights signal regions that most influenced a model class score."
    elif "mit" in q or "database" in q:
        intro = "MIT-BIH is a standard annotated ECG dataset used to test arrhythmia classification systems."
    elif "danger" in q or "risk" in q or "ventricular" in q or "class v" in q:
        intro = "Class V is important because ventricular-origin beats can be associated with higher clinical risk."
    else:
        intro = "Here is the ECG education answer from the local knowledge base."

    parts = [intro]
    if lead:
        parts.append(lead)
    parts.append("\n".join(bullets))
    parts.append("For real symptoms or treatment decisions, use this only as study support and speak with a clinician.")
    return "\n\n".join(parts)


def chat(question: str, history: list[dict[str, str]] | None = None, pred_ctx: str = "") -> dict[str, object]:
    history = history or []
    safe = safety_check(question)
    if safe.blocked:
        return {"answer": safe.message, "sources": [], "status": safe.status}
    _, sources, docs = retrieve(question)
    answer = _answer_from_context(question, docs, pred_ctx)
    return {"answer": answer + DISCLAIMER, "sources": sources, "status": "SAFE"}


def _softmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).ravel()
    exp = np.exp(values - values.max())
    return exp / exp.sum()


def _model_candidates() -> list[Path]:
    patterns = [
        ECG_API_MODELS_DIR / "ecg_classifier_int8.onnx",
        ECG_API_MODELS_DIR / "ecg_classifier.onnx",
        MODELS_DIR / "ecg_classifier_int8.onnx",
        MODELS_DIR / "ecg_classifier.onnx",
    ]
    return [path for path in patterns if path.exists()]


_ECG_SESSION = None
_ECG_INPUT_NAME = None
_MODEL_LOAD_ERROR = None


def load_ecg_model() -> bool:
    global _ECG_SESSION, _ECG_INPUT_NAME, _MODEL_LOAD_ERROR
    if _ECG_SESSION is not None:
        return True
    candidates = _model_candidates()
    if not candidates:
        _MODEL_LOAD_ERROR = "No ONNX model found; using deterministic demo predictions."
        return False
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(candidates[0]), providers=["CPUExecutionProvider"])
        _ECG_SESSION = session
        _ECG_INPUT_NAME = session.get_inputs()[0].name
        _MODEL_LOAD_ERROR = None
        return True
    except Exception as exc:  # pragma: no cover - depends on local runtime
        _MODEL_LOAD_ERROR = str(exc)
        return False


def predict_ecg(signal: Iterable[float] | None = None) -> dict[str, object]:
    if signal is None:
        signal = np.random.default_rng().normal(0, 1, SEG_LEN)
    x = np.asarray(list(signal), dtype=np.float32).ravel()
    if x.shape[0] < SEG_LEN:
        x = np.pad(x, (0, SEG_LEN - x.shape[0]))
    elif x.shape[0] > SEG_LEN:
        x = x[:SEG_LEN]

    mn = float(x.min())
    mx = float(x.max())
    if mx > mn:
        x = 2 * (x - mn) / (mx - mn) - 1

    started = time.perf_counter()
    if load_ecg_model():
        raw = np.asarray(_ECG_SESSION.run(None, {_ECG_INPUT_NAME: x.reshape(1, 1, SEG_LEN)})[0]).ravel()[:5]
        probs = raw if raw.min() >= 0 and abs(float(raw.sum()) - 1) < 0.01 else _softmax(raw)
        mode = "onnx-cpu"
    else:
        seed = int(abs(float(x.sum())) * 100000) % (2**32)
        probs = np.random.default_rng(seed).dirichlet(np.ones(5) * 0.8)
        mode = "demo"
    latency_ms = (time.perf_counter() - started) * 1000

    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum()
    idx = int(np.argmax(probs))
    cls = AAMI_CLASSES[idx]
    return {
        "class": cls,
        "confidence": float(probs[idx]),
        "risk": RISK_MAP[cls],
        "desc": CLASS_DESC[cls],
        "probs": {AAMI_CLASSES[i]: round(float(probs[i]), 4) for i in range(5)},
        "latency_ms": round(latency_ms, 3),
        "mode": mode,
        "model_error": _MODEL_LOAD_ERROR,
    }


def prediction_context(prediction: dict[str, object]) -> str:
    return (
        f"Current ECG prediction: class {prediction['class']} ({prediction['desc']}), "
        f"confidence {float(prediction['confidence']):.2f}, risk {prediction['risk']}, "
        f"probabilities {prediction['probs']}."
    )


def context_from_project1_json(path: str | os.PathLike[str]) -> dict[str, object]:
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    cls = data["arrhythmia_class"]
    return {
        "class": cls,
        "confidence": float(data["confidence"]),
        "risk": RISK_MAP.get(cls, "UNKNOWN"),
        "desc": CLASS_DESC.get(cls, cls),
        "probs": {k: round(float(v), 4) for k, v in data.get("all_class_probs", {}).items()},
        "shap_indices": data.get("top10_shap_indices"),
        "shap_values": data.get("top10_shap_values"),
        "latency_ms": data.get("inference_latency_ms"),
        "mode": "project1-json",
    }


def save_audit(question: str, status: str) -> None:
    log_path = RESULTS_DIR / "chatbot_audit_log.csv"
    cleaned = question.replace("\n", " ")[:120]
    with open(log_path, "a", encoding="utf-8") as file:
        file.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')},{json.dumps(cleaned)},{status}\n")


def smoke_test() -> None:
    print("Safety:", safety_check("what is class V").status)
    pred = predict_ecg()
    print("Prediction:", pred["class"], pred["confidence"], pred["mode"])
    response = chat("What is class V and why is it dangerous?", pred_ctx=prediction_context(pred))
    print("Chat:", str(response["answer"])[:300].replace("\n", " "))
    print("Sources:", response["sources"])


if __name__ == "__main__":
    smoke_test()
