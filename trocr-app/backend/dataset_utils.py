"""
Lightweight training-data collector.

Every time the person fixes a line of recognized text in the UI, that
correction (the exact line-image crop + the corrected transcription) can
be saved here. Over time this builds a small labeled dataset of the
person's own handwriting, which train.py then uses to fine-tune the
model specifically on how they write -- this is what actually makes
recognition "very very correct" for a given person/notebook, since no
generic pretrained model can be perfectly tuned to everyone's handwriting.
"""
import os
import csv
import uuid
import threading

DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_CSV = os.path.join(DATASET_DIR, "labels.csv")

_lock = threading.Lock()


def _ensure_dirs():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    if not os.path.exists(LABELS_CSV):
        with open(LABELS_CSV, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["filename", "text"])


def save_correction(image_bytes: bytes, text: str) -> dict:
    """Saves one corrected line as a training sample. Returns dataset stats."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Corrected text cannot be empty.")
    if not image_bytes:
        raise ValueError("No image data received.")

    _ensure_dirs()
    filename = f"{uuid.uuid4().hex}.png"

    with _lock:
        with open(os.path.join(IMAGES_DIR, filename), "wb") as f:
            f.write(image_bytes)
        with open(LABELS_CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([filename, text])

    return get_stats()


def get_stats() -> dict:
    _ensure_dirs()
    count = 0
    try:
        with open(LABELS_CSV, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)  # header
            count = sum(1 for _ in reader)
    except FileNotFoundError:
        count = 0

    # A handful of samples won't move the needle; be honest about that.
    if count == 0:
        readiness = "No corrections saved yet."
    elif count < 30:
        readiness = f"{count} samples saved -- collect at least ~30-50 for a noticeable improvement."
    elif count < 100:
        readiness = f"{count} samples saved -- enough for a solid first fine-tune (run train.py)."
    else:
        readiness = f"{count} samples saved -- great dataset size for a strong fine-tune."

    return {"sample_count": count, "readiness": readiness}
