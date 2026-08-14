import hashlib
import nltk
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer

# Ensure nltk resources are initialized
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except Exception:
    pass

# Global caches
_summary_cache = {}
_abstractive_pipeline = None

def get_abstractive_pipeline():
    """Lazily loads the abstractive summarizer pipeline using transformers."""
    global _abstractive_pipeline
    if _abstractive_pipeline is None:
        from transformers import pipeline
        import torch
        device = 0 if torch.cuda.is_available() else -1
        print(f"[SUMMARIZER] Lazy loading 'sshleifer/distilbart-cnn-12-6' pipeline on device={device}...")
        # Load local distilbart model
        _abstractive_pipeline = pipeline(
            "summarization",
            model="sshleifer/distilbart-cnn-12-6",
            device=device
        )
    return _abstractive_pipeline

def run_extractive_summary(text: str, summary_length: str) -> str:
    """Uses TextRank algorithm to extract top sentences from a document."""
    try:
        sentences = nltk.sent_tokenize(text)
    except Exception:
        # Fallback if sentence tokenize fails
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        
    total_sentences = len(sentences)
    if total_sentences <= 1:
        return text
        
    # Map lengths to sentence counts
    if summary_length == "short":
        num_sentences = max(1, min(2, total_sentences // 2))
    elif summary_length == "medium":
        num_sentences = max(2, min(5, total_sentences // 2))
    else: # long
        num_sentences = max(3, min(8, total_sentences // 2))
        
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = TextRankSummarizer()
        summary = summarizer(parser.document, num_sentences)
        summary_sentences = [str(sentence) for sentence in summary]
        return " ".join(summary_sentences)
    except Exception as e:
        print(f"[SUMMARIZER] Sumy TextRank failed: {e}. Falling back to subset of sentences.")
        return " ".join(sentences[:num_sentences])

def run_abstractive_summary(text: str, summary_length: str) -> str:
    """Uses distilbart model to generate abstractive summarization with chunking support."""
    words = text.strip().split()
    total_words = len(words)
    if total_words < 10:
        return text
        
    # Map lengths to target min/max lengths
    if summary_length == "short":
        max_len = 50
        min_len = 15
    elif summary_length == "medium":
        max_len = 150
        min_len = 50
    else: # long
        max_len = 300
        min_len = 100
        
    # distilbart cnn model has a max limit of 1024 tokens.
    # Split text into chunks of 600 words to process safely.
    chunk_size = 600
    chunks = [" ".join(words[i : i + chunk_size]) for i in range(0, total_words, chunk_size)]
    
    pipe = get_abstractive_pipeline()
    summaries = []
    
    for chunk in chunks:
        chunk_word_count = len(chunk.split())
        if chunk_word_count < 25:
            summaries.append(chunk)
            continue
            
        cur_max_len = min(max_len, chunk_word_count)
        cur_min_len = min(min_len, cur_max_len - 5)
        
        if cur_min_len < 5:
            cur_min_len = 5
        if cur_max_len <= cur_min_len:
            cur_max_len = cur_min_len + 10
            
        res = pipe(chunk, max_length=cur_max_len, min_length=cur_min_len, do_sample=False)
        if res and "summary_text" in res[0]:
            summaries.append(res[0]["summary_text"])
            
    return " ".join(summaries)

def summarize_text(text: str, mode: str = "extractive", summary_length: str = "medium") -> tuple[str, dict]:
    """
    Summarizes text and returns (summary, stats_dict). Uses hashing to cache summaries.
    """
    cleaned_text = text.strip()
    if not cleaned_text:
        return "", {"original_words": 0, "summary_words": 0, "ratio": 0.0, "cached": False}
        
    original_words = len(cleaned_text.split())
    
    # Compute cache key from hash
    cache_key = hashlib.sha256(f"{cleaned_text}_{mode}_{summary_length}".encode("utf-8")).hexdigest()
    if cache_key in _summary_cache:
        summary, stats = _summary_cache[cache_key]
        stats_copy = stats.copy()
        stats_copy["cached"] = True
        return summary, stats_copy
        
    if mode == "abstractive":
        try:
            summary = run_abstractive_summary(cleaned_text, summary_length)
        except Exception as e:
            print(f"[WARNING] Abstractive summarization failed: {e}. Falling back to extractive mode.")
            summary = run_extractive_summary(cleaned_text, summary_length)
    else:
        summary = run_extractive_summary(cleaned_text, summary_length)
        
    summary_words = len(summary.split())
    ratio = round(summary_words / max(1, original_words), 3)
    
    stats = {
        "original_words": original_words,
        "summary_words": summary_words,
        "ratio": ratio,
        "cached": False
    }
    
    _summary_cache[cache_key] = (summary, stats)
    return summary, stats
