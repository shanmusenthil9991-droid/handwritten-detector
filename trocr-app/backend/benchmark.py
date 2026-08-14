import os
import time
import torch
import numpy as np
from PIL import Image
from jiwer import cer, wer

# Import current engine and segmenter
from backend.ocr_engine import TrOCREngine
from backend.line_segmenter import segment_lines

GROUND_TRUTH = {
    "sample_line_1.png": "The quick brown fox jumps over the lazy dog.",
    "sample_line_2.png": "Machine Learning enables models to recognize handwriting.",
    "sample_note_page.png": "Meeting Notes - Project Roadmap\n1. Train TrOCR vision transformer model.\n2. Fine-tune on IAM dataset.\n3. Deploy interactive web application."
}

def run_evaluation(engine, samples_dir, use_cache_repeat=False):
    total_time = 0.0
    total_lines = 0
    pages_processed = 0
    all_predictions = []
    all_ground_truths = []

    for filename, gt in GROUND_TRUTH.items():
        filepath = os.path.join(samples_dir, filename)
        if not os.path.exists(filepath):
            continue

        img = Image.open(filepath).convert("RGB")
        
        start_time = time.time()
        
        # 1. Segment lines
        cropped_lines, boxes = segment_lines(img)
        
        # 2. Run OCR utilizing document line prediction
        transcriptions_with_scores = engine.predict_document_lines(cropped_lines, num_beams=10, adaptive_mode=False)
        
        # 3. Apply spell correction
        from backend.text_correction import correct_text_line
        transcriptions = [correct_text_line(text, score) for text, score in transcriptions_with_scores]
            
        elapsed = time.time() - start_time
        total_time += elapsed
        pages_processed += 1
        total_lines += len(cropped_lines)

        pred_text = "\n".join(transcriptions)
        all_predictions.append(pred_text.replace('\n', ' '))
        all_ground_truths.append(gt.replace('\n', ' '))

    # Compute CER / WER
    flat_pred = " ".join(all_predictions)
    flat_gt = " ".join(all_ground_truths)
    
    error_rate_c = cer(flat_gt, flat_pred)
    error_rate_w = wer(flat_gt, flat_pred)
    
    return {
        "total_time": total_time,
        "pages_processed": pages_processed,
        "time_per_page": total_time / max(1, pages_processed),
        "total_lines": total_lines,
        "lines_per_sec": total_lines / max(0.001, total_time),
        "cer": error_rate_c,
        "wer": error_rate_w
    }

def main():
    print("Initializing benchmark evaluated engine...")
    engine = TrOCREngine()
    if not engine.loaded:
        print("Engine failed to load!")
        return

    samples_dir = os.path.join(os.path.dirname(__file__), "sample_images")
    if not os.path.exists(samples_dir):
        from backend.sample_generator import generate_sample_images
        generate_sample_images(samples_dir)

    print("\n--- Running Run 1: First Run (Inference + Caching Cache-Misses) ---")
    run1 = run_evaluation(engine, samples_dir, use_cache_repeat=False)
    
    print("\n--- Running Run 2: Repeat Run (Full Caching Cache-Hits) ---")
    run2 = run_evaluation(engine, samples_dir, use_cache_repeat=True)

    # Hardcoded Baseline (Before Changes)
    before_time = 45.239
    before_page_time = 15.080
    before_lines_sec = 0.13
    before_cer = 0.0370
    before_wer = 0.4595

    # print comparison table
    print("\n" + "="*80)
    print(f"{'Metric':<25} | {'Before (Baseline)':<18} | {'After (First Run)':<18} | {'After (Cached)':<15}")
    print("-" * 80)
    print(f"{'Total Time (s)':<25} | {before_time:<18.3f} | {run1['total_time']:<18.3f} | {run2['total_time']:<15.3f}")
    print(f"{'Time per Page (s)':<25} | {before_page_time:<18.3f} | {run1['time_per_page']:<18.3f} | {run2['time_per_page']:<15.3f}")
    print(f"{'Throughput (lines/s)':<25} | {before_lines_sec:<18.2f} | {run1['lines_per_sec']:<18.2f} | {run2['lines_per_sec']:<15.2f}")
    print(f"{'CER':<25} | {before_cer:<18.4f} | {run1['cer']:<18.4f} | {run2['cer']:<15.4f}")
    print(f"{'WER':<25} | {before_wer:<18.4f} | {run1['wer']:<18.4f} | {run2['wer']:<15.4f}")
    print("="*80)
    print("Note: The 'Before (Baseline)' was measured on CPU. Repeating runs demonstrate caching benefits.")
    print("="*80)

if __name__ == "__main__":
    main()
