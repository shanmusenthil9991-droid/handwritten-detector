import os
import io
import time
import uuid
import asyncio
import threading
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel

from backend.ocr_engine import TrOCREngine
from backend.line_segmenter import segment_lines
from backend.sample_generator import generate_sample_images
from backend import dataset_utils

app = FastAPI(title="TrOCR Multi-Page Handwritten Text Recognition API", version="1.1.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ocr_engine = None
loading_in_progress = False
jobs = {}

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "sample_images")
generate_sample_images(SAMPLES_DIR)

def init_ocr_engine_background():
    global ocr_engine, loading_in_progress
    if ocr_engine is not None or loading_in_progress:
        return
    loading_in_progress = True
    print("[INIT] Starting asynchronous TrOCR model initialization...")
    ocr_engine = TrOCREngine()
    loading_in_progress = False

@app.on_event("startup")
def startup_event():
    # Start model loading in a non-blocking background thread
    threading.Thread(target=init_ocr_engine_background, daemon=True).start()

@app.get("/api/status")
def get_status():
    if ocr_engine and ocr_engine.loaded:
        return {
            "status": "ready",
            "device": ocr_engine.device.upper(),
            "model_path": ocr_engine.model_path,
            "is_fine_tuned": "finetuned" in ocr_engine.model_path.lower()
        }
    elif loading_in_progress or ocr_engine is None:
        return {
            "status": "initializing",
            "device": "CPU/GPU",
            "model_path": "Loading weights...",
            "is_fine_tuned": False
        }
    else:
        return {
            "status": "error",
            "device": "CPU",
            "model_path": "Failed to load",
            "is_fine_tuned": False,
            "error": getattr(ocr_engine, "last_error", None) or "Unknown error during model load. Check the server terminal for details."
        }

@app.post("/api/ocr/line")
async def ocr_line(file: UploadFile = File(...)):
    if not ocr_engine or not ocr_engine.loaded:
        raise HTTPException(status_code=503, detail="Model is still initializing. Please wait 10 seconds and try again.")
        
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File uploaded must be an image.")
        
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    start_time = time.time()
    # Runs handwritten model by default. Offloaded to a worker thread so a
    # slow request never blocks the event loop (and other requests, like
    # /api/status polling) from being served in the meantime.
    text = await asyncio.to_thread(ocr_engine.predict_line, image)
    proc_time = round(time.time() - start_time, 3)
    
    return {
        "text": text,
        "processing_time": proc_time,
        "char_count": len(text),
        "word_count": len(text.split())
    }

@app.post("/api/ocr/document")
async def ocr_document(file: UploadFile = File(...)):
    if not ocr_engine or not ocr_engine.loaded:
        raise HTTPException(status_code=503, detail="Model is still initializing. Please wait 10 seconds and try again.")
        
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File uploaded must be an image.")
        
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    start_time = time.time()

    def _run():
        # 1. OpenCV Segment lines with hybrid projection segmenter
        cropped_lines, boxes = segment_lines(image)

        # 2. Run TrOCR inference on segmented lines (handwritten model
        #    only by default -- see ocr_engine.predict_document_lines /
        #    TROCR_ENABLE_PRINTED_FALLBACK for the optional fallback)
        adaptive_mode = len(cropped_lines) > 40
        transcriptions_with_scores = ocr_engine.predict_document_lines(
            cropped_lines, num_beams=4, adaptive_mode=adaptive_mode
        )

        # 3. Apply spell-correction
        from backend.text_correction import correct_text_line
        transcriptions = [correct_text_line(text, score) for text, score in transcriptions_with_scores]
        return boxes, transcriptions

    # Offloaded to a worker thread so this request never blocks the event
    # loop / other concurrent requests.
    boxes, transcriptions = await asyncio.to_thread(_run)
        
    proc_time = round(time.time() - start_time, 3)
    
    results = []
    full_text_lines = []
    
    for box, text in zip(boxes, transcriptions):
        results.append({
            "id": box["id"],
            "box": box,
            "text": text
        })
        full_text_lines.append(text)
        
    full_text = "\n".join(full_text_lines)
    
    return {
        "lines": results,
        "full_text": full_text,
        "line_count": len(results),
        "total_words": len(full_text.split()),
        "total_chars": len(full_text),
        "processing_time": proc_time
    }

# ==================== JOB PROCESSOR FOR BATCH & PDF ====================

def run_ocr_job(job_id: str, files_data: List[bytes], is_pdf: bool):
    """Processes PDF pages or images in a background thread."""
    jobs[job_id]["status"] = "processing"
    jobs[job_id]["progress"] = "Initializing ingestion..."
    
    start_time = time.time()
    all_crops = []
    crop_metadata = []
    total_pages = 0
    page_images_bytes = []
    
    try:
        if is_pdf:
            import fitz
            doc = fitz.open(stream=files_data[0], filetype="pdf")
            total_pages = len(doc)
            
            for page_idx in range(total_pages):
                jobs[job_id]["progress"] = f"page {page_idx + 1}/{total_pages} done"
                
                # Streaming page render at 2.0x zoom (144 DPI)
                page = doc.load_page(page_idx)
                matrix = fitz.Matrix(2.0, 2.0)
                pix = page.get_pixmap(matrix=matrix)
                img_data = pix.tobytes("png")
                page_images_bytes.append(img_data)
                
                # Open image and run segment_lines
                page_img = Image.open(io.BytesIO(img_data)).convert("RGB")
                cropped_lines, boxes = segment_lines(page_img)
                
                # Release memory immediately
                page_img.close()
                
                for line_id, (crop, box) in enumerate(zip(cropped_lines, boxes)):
                    all_crops.append(crop)
                    crop_metadata.append({
                        "page_idx": page_idx,
                        "line_id": line_id,
                        "box": box
                    })
            doc.close()
        else:
            # Multi-image batch upload
            total_pages = len(files_data)
            for page_idx, file_bytes in enumerate(files_data):
                jobs[job_id]["progress"] = f"page {page_idx + 1}/{total_pages} done"
                
                page_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
                page_images_bytes.append(file_bytes)
                cropped_lines, boxes = segment_lines(page_img)
                page_img.close()
                
                for line_id, (crop, box) in enumerate(zip(cropped_lines, boxes)):
                    all_crops.append(crop)
                    crop_metadata.append({
                        "page_idx": page_idx,
                        "line_id": line_id,
                        "box": box
                    })

        if not all_crops:
            raise Exception("No text lines detected in the uploaded document(s).")

        # Adaptive Speed Mode Trigger (total lines > 40 or pages > 3)
        adaptive_mode = (total_pages > 3) or (len(all_crops) > 40)
        num_beams = 2 if adaptive_mode else 4
        
        jobs[job_id]["progress"] = f"Running OCR on {len(all_crops)} lines across {total_pages} pages (Adaptive Speed={adaptive_mode})..."
        
        global ocr_engine
        if ocr_engine is None or not ocr_engine.loaded:
            raise Exception("OCR Model Engine is still initializing.")

        # Batch prediction across all line crops
        transcriptions_with_scores = ocr_engine.predict_document_lines(
            all_crops,
            num_beams=num_beams,
            adaptive_mode=adaptive_mode
        )
        
        # Apply Spell Correction
        from backend.text_correction import correct_text_line
        corrected_transcriptions = []
        for text, score in transcriptions_with_scores:
            corrected_transcriptions.append((correct_text_line(text, score), score))
            
        # Reassemble results per page
        pages_results = []
        for page_idx in range(total_pages):
            pages_results.append({
                "page_index": page_idx,
                "lines": [],
                "full_text": "",
                "line_count": 0,
                "total_words": 0,
                "total_chars": 0
            })
            
        for idx, (corrected_text, score) in enumerate(corrected_transcriptions):
            meta = crop_metadata[idx]
            p_idx = meta["page_idx"]
            pages_results[p_idx]["lines"].append({
                "id": meta["line_id"],
                "box": meta["box"],
                "text": corrected_text,
                "confidence": score
            })
            
        # Sort and build text outputs per page
        combined_text_lines = []
        for page_idx in range(total_pages):
            page_data = pages_results[page_idx]
            page_data["lines"].sort(key=lambda x: x["id"])
            
            line_texts = [line["text"] for line in page_data["lines"]]
            page_full_text = "\n".join(line_texts)
            
            page_data["full_text"] = page_full_text
            page_data["line_count"] = len(page_data["lines"])
            page_data["total_words"] = len(page_full_text.split())
            page_data["total_chars"] = len(page_full_text)
            
            combined_text_lines.append(page_full_text)
            
        full_document_text = "\n\n".join(combined_text_lines)
        processing_time = round(time.time() - start_time, 3)
        
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["progress"] = "100%"
        jobs[job_id]["completed_at"] = time.time()
        jobs[job_id]["pages_images"] = page_images_bytes
        jobs[job_id]["result"] = {
            "pages": pages_results,
            "full_text": full_document_text,
            "total_words": len(full_document_text.split()),
            "total_chars": len(full_document_text),
            "processing_time": processing_time
        }
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        jobs[job_id]["completed_at"] = time.time()

# ==================== OCR ENDPOINTS (MULTI-PAGE & PDF) ====================

@app.post("/api/ocr/batch")
async def ocr_batch(files: List[UploadFile] = File(...)):
    if not ocr_engine or not ocr_engine.loaded:
        raise HTTPException(status_code=503, detail="Model is still initializing. Please wait and try again.")
        
    for file in files:
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="All files in a batch upload must be images.")
            
    job_id = str(uuid.uuid4())
    files_data = [await file.read() for file in files]
    
    jobs[job_id] = {
        "job_id": job_id,
        "status": "pending",
        "progress": "Pending in queue...",
        "result": None,
        "error": None,
        "created_at": time.time(),
        "completed_at": None
    }
    
    threading.Thread(target=run_ocr_job, args=(job_id, files_data, False), daemon=True).start()
    return {"job_id": job_id}

@app.post("/api/ocr/pdf")
async def ocr_pdf(file: UploadFile = File(...)):
    if not ocr_engine or not ocr_engine.loaded:
        raise HTTPException(status_code=503, detail="Model is still initializing. Please wait and try again.")
        
    if not file.filename.lower().endswith(".pdf") and file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="File must be a valid PDF.")
        
    job_id = str(uuid.uuid4())
    pdf_data = await file.read()
    
    jobs[job_id] = {
        "job_id": job_id,
        "status": "pending",
        "progress": "Pending in queue...",
        "result": None,
        "error": None,
        "created_at": time.time(),
        "completed_at": None
    }
    
    threading.Thread(target=run_ocr_job, args=(job_id, [pdf_data], True), daemon=True).start()
    return {"job_id": job_id}

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    # Exclude raw binary page image bytes from the JSON response; they are
    # served separately via /api/jobs/{job_id}/pages/{page_idx}.
    return {k: v for k, v in job.items() if k != "pages_images"}

@app.get("/api/jobs/{job_id}/pages/{page_idx}")
def get_job_page_image(job_id: str, page_idx: int):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    if "pages_images" not in job or page_idx < 0 or page_idx >= len(job["pages_images"]):
        raise HTTPException(status_code=404, detail="Page image not found")
    return Response(content=job["pages_images"][page_idx], media_type="image/png")

# ==================== SUMMARIZATION ENDPOINT ====================

class SummarizeRequest(BaseModel):
    full_text: Optional[str] = None
    job_id: Optional[str] = None
    mode: Optional[str] = "extractive"
    summary_length: Optional[str] = "medium"

@app.post("/api/summarize")
def summarize(req: SummarizeRequest):
    text = ""
    page_summaries = []
    
    if req.job_id:
        if req.job_id not in jobs:
            raise HTTPException(status_code=404, detail="Job not found")
        job = jobs[req.job_id]
        if job["status"] != "completed":
            raise HTTPException(status_code=400, detail="Job has not completed yet")
            
        text = job["result"]["full_text"]
        
        # Summarize page-by-page
        from backend.summarizer import summarize_text
        for page in job["result"]["pages"]:
            p_text = page["full_text"]
            if p_text.strip():
                p_sum, _ = summarize_text(p_text, req.mode, req.summary_length)
                page_summaries.append(p_sum)
            else:
                page_summaries.append("")
    elif req.full_text:
        text = req.full_text
    else:
        raise HTTPException(status_code=400, detail="Must provide either full_text or job_id")
        
    from backend.summarizer import summarize_text
    doc_summary, stats = summarize_text(text, req.mode, req.summary_length)
    
    response = {
        "document_summary": doc_summary,
        "original_words": stats["original_words"],
        "summary_words": stats["summary_words"],
        "compression_ratio": stats["ratio"],
        "cached": stats["cached"]
    }
    
    if req.job_id:
        response["page_summaries"] = page_summaries
        
    return response

# ==================== TRAINING DATA (accuracy feedback loop) ====================

@app.post("/api/correct")
async def save_correction(file: UploadFile = File(...), text: str = File(...)):
    """
    Saves a person-corrected (line image + fixed text) pair as training
    data. Run train.py afterwards to fine-tune the model on these -- the
    app auto-loads the result (./trocr-finetuned-notes) on next restart.
    """
    try:
        image_bytes = await file.read()
        stats = dataset_utils.save_correction(image_bytes, text)
        return {"status": "saved", **stats}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/correct/stats")
def correction_stats():
    return dataset_utils.get_stats()

# ==================== SAMPLES & STATIC FILES ====================

@app.get("/api/samples")
def get_samples():
    if not os.path.exists(SAMPLES_DIR):
        return {"samples": []}
    files = [f for f in os.listdir(SAMPLES_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))]
    return {"samples": files}

@app.get("/api/samples/{filename}")
def get_sample_image(filename: str):
    file_path = os.path.join(SAMPLES_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(file_path)

# Serve Frontend Static Files
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/")
def read_root():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "TrOCR API active. Frontend index.html not found."}
