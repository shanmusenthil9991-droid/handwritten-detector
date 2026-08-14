import os
import time
import threading
import traceback
import torch
import hashlib
import numpy as np
import cv2
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, RobertaTokenizer, AutoImageProcessor
from collections import OrderedDict

# Silence Transformers' informational logging (the "missing pooler.dense
# weights" table you see on load is 100% expected -- TrOCR's encoder never
# uses a pooling head, so those weights are always freshly initialized and
# unused -- but it reads like an error, so we hide it). Real failures still
# raise exceptions and are caught/printed explicitly below.
try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
except Exception:
    pass
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Keep CPU inference snappy on multi-core machines, but never crash on
# systems where thread count can't be queried.
try:
    _cpu_count = os.cpu_count() or 4
    torch.set_num_threads(max(1, _cpu_count))
except Exception:
    pass

# The printed-text fallback model used to be lazily downloaded the FIRST
# time a low-confidence line was hit -- i.e. in the middle of a live OCR
# request. On a fresh machine that meant a ~1.3GB download blocking the
# request with zero UI feedback (the "stuck on Preparing..." bug). It's
# now OFF by default so recognition is always fast and predictable. Set
# TROCR_ENABLE_PRINTED_FALLBACK=1 if you want it -- it will then be
# downloaded once, eagerly, at startup (before the app reports "ready"),
# never mid-request.
ENABLE_PRINTED_FALLBACK = os.environ.get("TROCR_ENABLE_PRINTED_FALLBACK", "0") == "1"


def enhance_line_image(pil_img: Image.Image) -> Image.Image:
    """
    Cleans up a single text-line crop before it reaches TrOCR. This is the
    single biggest lever for accuracy on real-world photos/scans, since the
    model was trained on fairly clean line crops:
      1. Upscale small crops -- TrOCR's own resize to 384x384 blurs tiny
         source crops into mush; upscaling first with cubic interpolation
         keeps strokes legible.
      2. CLAHE contrast normalization -- evens out shadows/uneven lighting
         from phone photos so ink reliably stands out from the page.
      3. Mild denoise -- removes JPEG/scan speckle without smearing strokes.
    Always returns an RGB PIL image; falls back to the original on any
    processing error so a bad frame never breaks a request.
    """
    try:
        w, h = pil_img.size
        if h < 8 or w < 8:
            return pil_img.convert("RGB")

        arr = np.array(pil_img.convert("RGB"))

        # 1. Upscale short crops so fine strokes survive the model's internal resize
        target_h = 64
        if h < target_h:
            scale = target_h / float(h)
            new_w = max(1, int(w * scale))
            arr = cv2.resize(arr, (new_w, target_h), interpolation=cv2.INTER_CUBIC)

        # 2. CLAHE contrast enhancement on the luminance channel only
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        # 3. Light denoise (edge-preserving)
        arr = cv2.fastNlMeansDenoisingColored(arr, None, 3, 3, 7, 15)

        return Image.fromarray(arr)
    except Exception:
        return pil_img.convert("RGB")


def _load_processor_and_model(path: str, retries: int = 2, low_cpu_mem_usage: bool = True):
    """Loads a TrOCR processor + model with a couple of retries, since the
    first-run download from the Hugging Face Hub is the single most common
    point of failure (flaky network / rate limiting)."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            tokenizer = RobertaTokenizer.from_pretrained(path, use_fast=False)
            image_proc = AutoImageProcessor.from_pretrained(path)
            processor = TrOCRProcessor(image_processor=image_proc, tokenizer=tokenizer)
            model = VisionEncoderDecoderModel.from_pretrained(
                path, low_cpu_mem_usage=low_cpu_mem_usage
            )
            return processor, model
        except Exception as e:
            last_err = e
            print(f"[WARNING] Attempt {attempt}/{retries} to load '{path}' failed: {e}")
            time.sleep(1.5)
    raise last_err


class TrOCREngine:
    """
    Loads the handwritten TrOCR model eagerly at startup -- this is the
    only model used by default, so every OCR request is fast and
    predictable with zero risk of a mid-request download.

    The printed-text fallback model is opt-in (TROCR_ENABLE_PRINTED_FALLBACK=1)
    and, when enabled, is loaded eagerly at startup too, before the app
    reports itself "ready". It is never loaded lazily inside a request.
    """

    def __init__(self, model_name_or_path: str = "microsoft/trocr-base-handwritten"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_path = model_name_or_path

        # Check if fine-tuned checkpoint exists locally
        local_candidates = [
            "./trocr-finetuned-notes",
            "../trocr-finetuned-notes",
            "../../trocr-finetuned-notes"
        ]
        for candidate in local_candidates:
            if os.path.exists(candidate) and os.path.exists(os.path.join(candidate, "config.json")):
                self.model_path = candidate
                break

        print(f"[INIT] Loading Handwritten Model from '{self.model_path}' on device: {self.device.upper()}...")

        # Cache setup (LRU)
        self.ocr_cache = OrderedDict()
        self.cache_max_size = 1000

        # Printed model (lazy)
        self.processor_pr = None
        self.model_pr = None
        self._printed_lock = threading.Lock()
        self._printed_loading = False

        self.loaded = False
        self.last_error = None
        try:
            self.processor_hw, self.model_hw = _load_processor_and_model(self.model_path)

            # FP16 Precision Tuning (CUDA only)
            self.use_fp16 = False
            if self.device == "cuda":
                try:
                    self.model_hw = self.model_hw.half()
                    self.use_fp16 = True
                    print("[INFO] Model configured to run in FP16 half-precision on CUDA.")
                except Exception as fp16_err:
                    print(f"[WARNING] FP16 conversion failed, falling back to FP32: {fp16_err}")

            self.model_hw.to(self.device)
            self.model_hw.eval()
            self.loaded = True
            print("[SUCCESS] Handwritten TrOCR model loaded successfully!")

            # Optional printed-model fallback: loaded eagerly HERE (still
            # inside startup, before `loaded` is used to unblock requests)
            # so it can never trigger a mid-request download.
            if ENABLE_PRINTED_FALLBACK:
                self._ensure_printed_model()
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            print(f"[ERROR] Failed to load handwritten model: {e}")
            print(traceback.format_exc())
            self.loaded = False

    def _ensure_printed_model(self):
        """Loads the printed-text fallback model (only called eagerly at
        startup when ENABLE_PRINTED_FALLBACK=1 -- never mid-request)."""
        if self.model_pr is not None:
            return True
        with self._printed_lock:
            if self.model_pr is not None:
                return True
            try:
                print("[INIT] Loading optional Printed Model 'microsoft/trocr-base-printed'...")
                processor_pr, model_pr = _load_processor_and_model("microsoft/trocr-base-printed")
                if self.use_fp16:
                    model_pr = model_pr.half()
                model_pr.to(self.device)
                model_pr.eval()
                self.processor_pr = processor_pr
                self.model_pr = model_pr
                print("[SUCCESS] Printed TrOCR model loaded successfully!")
                return True
            except Exception as e:
                print(f"[WARNING] Printed model failed to load, continuing with handwritten-only results: {e}")
                return False

    def get_image_hash(self, image: Image.Image) -> str:
        """Helper to generate MD5 hash from image pixels."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        return hashlib.md5(image.tobytes()).hexdigest()

    def predict_line(self, image: Image.Image, num_beams: int = 4, is_handwritten: bool = True) -> str:
        """Runs TrOCR on a single line PIL Image. Return the text using the cache if possible."""
        if not self.loaded:
            return "[Model Not Loaded]"
            
        h = self.get_image_hash(image)
        if h in self.ocr_cache:
            # Move to end (LRU behavior)
            text, score = self.ocr_cache.pop(h)
            self.ocr_cache[h] = (text, score)
            return text

        res = self.predict_batch_with_scores([image], batch_size=1, num_beams=num_beams, is_handwritten=is_handwritten)
        if res:
            return res[0][0]
        return ""

    def predict_batch(self, images: list[Image.Image]) -> list[str]:
        """Backward compatibility: Runs batch inference using handwritten model and default beams."""
        res = self.predict_batch_with_scores(images, batch_size=16, num_beams=4, is_handwritten=True)
        return [text for text, score in res]

    def predict_batch_with_scores(self, images: list[Image.Image], batch_size: int = 16, num_beams: int = 4, is_handwritten: bool = True) -> list[tuple[str, float]]:
        """Runs TrOCR inference in mini-batches, using caching, and returns (text, sequence_score) pairs."""
        if not self.loaded or not images:
            return []

        if is_handwritten or self.model_pr is None:
            # Either the handwritten model was requested, or the printed
            # fallback isn't enabled/loaded -- either way, never attempt to
            # load a model here. Loading only ever happens at startup.
            model, processor = self.model_hw, self.processor_hw
        else:
            model, processor = self.model_pr, self.processor_pr

        results = [None] * len(images)
        uncached_indices = []
        uncached_images = []

        # 1. Check cache first
        for idx, img in enumerate(images):
            img_hash = self.get_image_hash(img)
            if img_hash in self.ocr_cache:
                # Cache hit: fetch and refresh order
                text, score = self.ocr_cache.pop(img_hash)
                self.ocr_cache[img_hash] = (text, score)
                results[idx] = (text, score)
            else:
                uncached_indices.append(idx)
                uncached_images.append(img)

        # 2. Batch process uncached images
        if uncached_images:
            for i in range(0, len(uncached_images), batch_size):
                chunk_imgs = uncached_images[i : i + batch_size]
                chunk_indices = uncached_indices[i : i + batch_size]
                
                # Clean up each crop (contrast/denoise/upscale) before the
                # model ever sees it -- this is what makes the biggest
                # accuracy difference on real photos/scans.
                rgb_images = [enhance_line_image(img) for img in chunk_imgs]
                pixel_values = processor(rgb_images, return_tensors="pt").pixel_values.to(self.device)
                
                if self.use_fp16 and self.device == "cuda":
                    pixel_values = pixel_values.half()

                with torch.inference_mode():
                    outputs = model.generate(
                        pixel_values,
                        max_length=96,
                        num_beams=num_beams,
                        early_stopping=True,
                        no_repeat_ngram_size=3,
                        length_penalty=1.0,
                        repetition_penalty=1.2,
                        return_dict_in_generate=True,
                        output_scores=True
                    )

                generated_ids = outputs.sequences
                decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)
                
                # Check for sequences_scores (present when num_beams > 1)
                if hasattr(outputs, "sequences_scores") and outputs.sequences_scores is not None:
                    scores = outputs.sequences_scores.cpu().tolist()
                else:
                    scores = [0.0] * len(decoded)

                for orig_idx, text, score in zip(chunk_indices, decoded, scores):
                    text_str = text.strip()
                    img_hash = self.get_image_hash(images[orig_idx])
                    
                    # Update cache
                    if len(self.ocr_cache) >= self.cache_max_size:
                        self.ocr_cache.popitem(last=False)
                    self.ocr_cache[img_hash] = (text_str, score)
                    
                    results[orig_idx] = (text_str, score)

        return results

    def predict_document_lines(self, images: list[Image.Image], num_beams: int = 5, adaptive_mode: bool = False) -> list[tuple[str, float]]:
        """Processes lines and returns (text, score) pairs.

        Always runs the handwritten model first (it's the common case and
        is already loaded at startup). The printed-text model is only
        invoked as a fallback for lines the handwritten model was unsure
        about (score < -1.0), instead of running a full second beam-search
        pass over every single line -- this is what made document OCR slow
        before. `adaptive_mode` additionally lowers beam width for very
        large documents (many pages/lines) to keep things responsive.
        """
        if not images:
            return []

        hw_beams = 2 if adaptive_mode else num_beams
        hw_results = self.predict_batch_with_scores(images, batch_size=16, num_beams=hw_beams, is_handwritten=True)

        # Identify low confidence lines for printed-model fallback. Only
        # runs if the printed model was already loaded eagerly at startup
        # (ENABLE_PRINTED_FALLBACK=1) -- never loaded on demand here, so a
        # request can never stall on a mid-flight model download.
        fallback_indices = []
        fallback_imgs = []
        if self.model_pr is not None:
            for idx, (text, score) in enumerate(hw_results):
                if score < -1.0:
                    fallback_indices.append(idx)
                    fallback_imgs.append(images[idx])

        if fallback_imgs:
            pr_beams = 2 if adaptive_mode else min(num_beams, 4)
            pr_results = self.predict_batch_with_scores(fallback_imgs, batch_size=16, num_beams=pr_beams, is_handwritten=False)
            for f_idx, (pr_text, pr_score) in zip(fallback_indices, pr_results):
                hw_text, hw_score = hw_results[f_idx]
                if pr_score > hw_score:
                    hw_results[f_idx] = (pr_text, pr_score)

        return hw_results
