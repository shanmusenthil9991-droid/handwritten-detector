"""
Fine-tune TrOCR on YOUR handwriting.

No pretrained OCR model reads everyone's handwriting perfectly -- the way
to get "very very correct" recognition for a specific person/notebook is
to teach it examples of exactly how they write. This script does that:

  1. Reads every (line-image, corrected-text) pair you've saved via the
     "Save Correction" button in the app (stored under dataset/).
  2. Fine-tunes microsoft/trocr-base-handwritten (or an existing
     ./trocr-finetuned-notes checkpoint, so you can keep improving it
     over multiple rounds) on those pairs.
  3. Saves the result to ./trocr-finetuned-notes -- the app already
     checks for that folder on startup and will automatically use it
     instead of the generic base model, no other config needed.

USAGE
-----
  1. Use the app normally. Whenever it misreads a line, fix the text in
     the Line Inspection panel and click "Save Correction". Do this for
     at least ~30-50 lines for a noticeable improvement (more is better).
  2. Run:  python train.py
  3. Restart the app (python run.py). The banner will show "Fine-Tuned
     TrOCR" once it's using your trained checkpoint.
  4. Keep collecting corrections and re-running train.py any time -- it
     continues training from the last checkpoint by default.

Runs on CPU (slow but works) or GPU automatically if available.
"""
import argparse
import csv
import os
import sys

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    TrOCRProcessor,
    RobertaTokenizer,
    AutoImageProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(APP_DIR, "dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_CSV = os.path.join(DATASET_DIR, "labels.csv")
OUTPUT_DIR = os.path.join(APP_DIR, "trocr-finetuned-notes")
BASE_MODEL = "microsoft/trocr-base-handwritten"


class LineDataset(Dataset):
    def __init__(self, rows, processor, max_target_len=96):
        self.rows = rows
        self.processor = processor
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        filename, text = self.rows[idx]
        image = Image.open(os.path.join(IMAGES_DIR, filename)).convert("RGB")
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            text, padding="max_length", max_length=self.max_target_len, truncation=True
        ).input_ids
        labels = [l if l != self.processor.tokenizer.pad_token_id else -100 for l in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}


def load_rows():
    if not os.path.exists(LABELS_CSV):
        return []
    with open(LABELS_CSV, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        rows = [(r[0], r[1]) for r in reader if len(r) >= 2 and r[1].strip()]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs (default: 8)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (lower if you run out of memory)")
    parser.add_argument("--lr", type=float, default=5e-6, help="Learning rate")
    parser.add_argument("--from-scratch", action="store_true",
                         help="Start from the base pretrained model instead of continuing from an existing ./trocr-finetuned-notes checkpoint")
    parser.add_argument("--val-split", type=float, default=0.15, help="Fraction of samples held out for validation")
    args = parser.parse_args()

    rows = load_rows()
    if len(rows) < 8:
        print(f"[train.py] Only {len(rows)} corrected samples found in dataset/labels.csv.")
        print("[train.py] Collect at least ~8-10 (ideally 30-50+) corrections in the app first,")
        print("[train.py] using the 'Save Correction' button after fixing a misread line, then re-run this script.")
        sys.exit(1)

    start_path = BASE_MODEL
    if not args.from_scratch and os.path.exists(OUTPUT_DIR) and os.path.exists(os.path.join(OUTPUT_DIR, "config.json")):
        start_path = OUTPUT_DIR
        print(f"[train.py] Continuing training from existing checkpoint: {OUTPUT_DIR}")
    else:
        print(f"[train.py] Starting from base model: {BASE_MODEL}")

    print(f"[train.py] Loaded {len(rows)} corrected training samples.")

    tokenizer = RobertaTokenizer.from_pretrained(start_path, use_fast=False)
    image_processor = AutoImageProcessor.from_pretrained(start_path)
    processor = TrOCRProcessor(image_processor=image_processor, tokenizer=tokenizer)
    model = VisionEncoderDecoderModel.from_pretrained(start_path)

    model.config.decoder_start_token_id = tokenizer.cls_token_id or tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.sep_token_id or tokenizer.eos_token_id

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train.py] Training on device: {device.upper()}")
    if device == "cpu":
        print("[train.py] NOTE: CPU training is slow. A few dozen samples for a handful of")
        print("[train.py] epochs should still finish in a reasonable time on a modern laptop.")

    # Simple shuffle + split
    import random
    random.seed(42)
    shuffled = rows[:]
    random.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * args.val_split)) if len(shuffled) >= 8 else 0
    val_rows = shuffled[:n_val]
    train_rows = shuffled[n_val:]

    train_dataset = LineDataset(train_rows, processor)
    eval_dataset = LineDataset(val_rows, processor) if val_rows else None

    training_args = Seq2SeqTrainingArguments(
        output_dir=os.path.join(APP_DIR, ".train_checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        eval_strategy="epoch" if eval_dataset else "no",
        save_strategy="no",
        logging_steps=5,
        predict_with_generate=False,
        remove_unused_columns=False,
        report_to=[],
        fp16=(device == "cuda"),
        dataloader_num_workers=0,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=default_data_collator,
    )

    trainer.train()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    processor.tokenizer.save_pretrained(OUTPUT_DIR)
    processor.image_processor.save_pretrained(OUTPUT_DIR)

    print(f"\n[train.py] Done! Fine-tuned model saved to: {OUTPUT_DIR}")
    print("[train.py] Restart the app (python run.py) to use it -- it's auto-detected.")
    print("[train.py] Keep saving corrections and re-run this script any time to keep improving it.")


if __name__ == "__main__":
    main()
