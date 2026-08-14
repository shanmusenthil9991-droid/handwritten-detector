import re
from spellchecker import SpellChecker

# Initialize spell checker
spell = SpellChecker()

def correct_text_line(text: str, score: float) -> str:
    """
    Applies conditional spell correction based on the TrOCR line confidence score (log-probability).
    
    Rules:
    - score > -0.4 (High confidence): Skip spell-correction entirely.
    - -1.2 <= score <= -0.4 (Medium confidence): Apply spell-correction conservatively
      (only for words of length > 3 to avoid correcting proper short names or acronyms).
    - score < -1.2 (Low confidence): Apply spell-correction to all misspelled words.
    """
    # If the score indicates high confidence, do not alter the text.
    if score > -0.4:
        return text

    # Tokenize the line into words and non-words (preserving spaces and punctuation)
    tokens = re.split(r"(\b\w+\b)", text)
    corrected_tokens = []
    
    for token in tokens:
        # Check if the token is a alphabetical word
        if token.isalnum() and not token.isdigit():
            # SpellChecker works with lowercase strings
            lower_token = token.lower()
            unknown = spell.unknown([lower_token])
            
            if unknown:
                # Misspelled word detected.
                # Under medium confidence, we only correct words with more than 3 characters
                if score >= -1.2 and len(token) <= 3:
                    corrected_tokens.append(token)
                    continue
                
                # Retrieve the best candidate correction
                correction = spell.correction(lower_token)
                if correction:
                    # Restore original casing style
                    if token.isupper():
                        corrected_val = correction.upper()
                    elif token.istitle():
                        corrected_val = correction.title()
                    else:
                        corrected_val = correction
                    corrected_tokens.append(corrected_val)
                    continue
                    
            corrected_tokens.append(token)
        else:
            corrected_tokens.append(token)
            
    return "".join(corrected_tokens)
