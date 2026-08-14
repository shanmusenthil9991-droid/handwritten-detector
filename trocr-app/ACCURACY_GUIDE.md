# Getting the most accurate recognition

## 1. What's already automatic (no setup needed)
Every OCR request now runs through:
- **Auto-deskew** — straightens tilted photos/scans before reading.
- **Per-line contrast enhancement + denoise + upscaling** — cleans up
  shadows, low contrast, and small/blurry crops before the model sees them.
- **Tuned decoding** (`repetition_penalty`, `length_penalty`, longer max
  length) — fewer dropped/garbled words, especially on longer lines.
- Single-model inference only — no hidden downloads mid-request, so speed
  is consistent every time.

This alone noticeably improves accuracy on real photos vs. the original
version, with no extra work from you.

## 2. Getting it to recognize YOUR handwriting precisely
No generic pretrained model is perfectly tuned to any one person's
handwriting. To get "very very correct" results consistently, teach it:

1. Use the app normally.
2. Wherever a line is misread, open the **Line Inspection** panel, edit
   the text box for that line to the correct text, and click
   **💾 Save Correction**. This saves the exact line-image + your correct
   text under `dataset/`.
3. Do this for at least **~30-50 lines** (more is better — genuinely
   different words/styles help more than repeating the same ones).
4. Run:
   ```
   python train.py
   ```
   This fine-tunes the model on your samples and saves the result to
   `./trocr-finetuned-notes`.
5. Restart the app (`python run.py`). The header badge will switch to
   **"Fine-Tuned TrOCR"**, and it will now be tuned specifically to your
   handwriting/notes.
6. Keep collecting corrections over time and re-run `train.py` whenever
   you like — by default it continues training from the last checkpoint,
   so accuracy keeps compounding.

### Tips for best results
- Correct real mistakes, not lines that were already right — training on
  already-correct lines wastes samples.
- Include a mix of your different writing styles/pen types/lighting if
  they vary.
- If CPU training is too slow, run `train.py --epochs 4` for a quicker
  pass, or use a machine with a GPU.
