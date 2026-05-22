"""
================================================================================
RESEARCH-GRADE SENTIMENT PREPROCESSING MODULE
================================================================================
Advanced text preprocessing pipeline for sentiment analysis with:

  1. Contraction expansion        ("can't" → "can not")
  2. Emoji extraction & tagging   ("😍" → <EMOJI_POS_3.0>)
  3. Punctuation emphasis capture  ("!!!" → intensity ×1.6)
  4. ALL-CAPS detection            ("AMAZING" → intensity ×1.5)
  5. Elongation normalization      ("soooo" → "so" + elongation flag)
  6. Negation scope marking        ("not very good" → [NEG]very [NEG]good)
  7. URL / mention / hashtag handling
  8. Tokenization (unigram + bigram)

Mathematical Preprocessing Model:
  Given raw text T, produce:
    - token_list:     [w₁, w₂, ..., wₙ]
    - bigram_list:    [(w₁,w₂), (w₂,w₃), ..., (wₙ₋₁,wₙ)]
    - emoji_scores:   [e₁, e₂, ...]
    - caps_flags:     [bool₁, bool₂, ...]
    - negation_flags: [bool₁, bool₂, ...]
    - intensity_mult: float (from punctuation)

References:
  - VADER preprocessing (Hutto & Gilbert, 2014)
  - Christopher Potts (2011) Sentiment Symposium Tutorial
================================================================================
"""

import re
import unicodedata
from collections import namedtuple
from sentiment_lexicon import (
    NEGATION_WORDS, NEGATION_SCOPE_TERMINATORS, NEGATION_SCOPE_WINDOW,
    EMOJI_LEXICON, INTENSIFIERS, DIMINISHERS, PUNCTUATION_RULES,
)

# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────

PreprocessedResult = namedtuple("PreprocessedResult", [
    "original_text",
    "cleaned_text",           # after expansion, URL removal, lowercasing
    "tokens",                 # list[str]  unigrams
    "bigrams",                # list[str]  "word1 word2"
    "emoji_scores",           # list[float]
    "total_emoji_score",      # float
    "negation_mask",          # list[bool] per-token
    "caps_mask",              # list[bool] per-token (was ALL-CAPS?)
    "elongation_mask",        # list[bool] per-token (had elongation?)
    "punctuation_intensity",  # float ≥ 1.0
    "has_question_excl",      # bool  "?!" pattern
    "has_ellipsis",           # bool  "..." pattern
    "negation_compound_text", # str with NOT_ compound tokens (for TF-IDF)
])


# ──────────────────────────────────────────────────────────────────────────────
# 1. CONTRACTION EXPANSION
# ──────────────────────────────────────────────────────────────────────────────

CONTRACTIONS = {
    "can't":      "can not",     "cannot":     "can not",
    "won't":      "will not",    "wouldn't":   "would not",
    "shouldn't":  "should not",  "couldn't":   "could not",
    "mustn't":    "must not",    "needn't":    "need not",
    "don't":      "do not",      "doesn't":    "does not",
    "didn't":     "did not",     "isn't":      "is not",
    "aren't":     "are not",     "wasn't":     "was not",
    "weren't":    "were not",    "hasn't":     "has not",
    "haven't":    "have not",    "hadn't":     "had not",
    "ain't":      "is not",      "shan't":     "shall not",
    "i'm":        "i am",        "i'll":       "i will",
    "i'd":        "i would",     "i've":       "i have",
    "you're":     "you are",     "you'll":     "you will",
    "you'd":      "you would",   "you've":     "you have",
    "he's":       "he is",       "he'll":      "he will",
    "he'd":       "he would",    "she's":      "she is",
    "she'll":     "she will",    "she'd":      "she would",
    "it's":       "it is",       "it'll":      "it will",
    "we're":      "we are",      "we'll":      "we will",
    "we'd":       "we would",    "we've":      "we have",
    "they're":    "they are",    "they'll":    "they will",
    "they'd":     "they would",  "they've":    "they have",
    "that's":     "that is",     "there's":    "there is",
    "here's":     "here is",     "what's":     "what is",
    "who's":      "who is",      "let's":      "let us",
}

def expand_contractions(text):
    """Expand contractions so negation words become explicit."""
    # Sort by length descending so longer contractions match first
    for contraction, expansion in sorted(CONTRACTIONS.items(), key=lambda x: -len(x[0])):
        pattern = re.compile(re.escape(contraction), re.IGNORECASE)
        text = pattern.sub(expansion, text)
    return text


# Social-media and short-form normalization used before tokenization.
# The replacements are intentionally conservative: only whole-token aliases are
# expanded, so ordinary words are not rewritten accidentally.
SLANG_NORMALIZATION = {
    "u": "you",
    "ur": "your",
    "r": "are",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "thanx": "thanks",
    "ty": "thanks",
    "gr8": "great",
    "gud": "good",
    "luv": "love",
    "l8": "late",
    "l8r": "later",
    "b4": "before",
    "bc": "because",
    "bcz": "because",
    "cuz": "because",
    "coz": "because",
    "w/": "with",
    "w/o": "without",
    "imo": "in my opinion",
    "imho": "in my opinion",
    "idk": "i do not know",
    "smh": "shaking my head",
    "wtf": "what the fuck",
    "omg": "oh my god",
}


def normalize_slang(text):
    """Expand common social-media shorthand with whole-token matching."""
    for slang, expansion in sorted(SLANG_NORMALIZATION.items(), key=lambda x: -len(x[0])):
        pattern = re.compile(r"(?<!\w)" + re.escape(slang) + r"(?!\w)", re.IGNORECASE)
        text = pattern.sub(expansion, text)
    return text


# ──────────────────────────────────────────────────────────────────────────────
# 2. EMOJI EXTRACTION
# ──────────────────────────────────────────────────────────────────────────────

# Regex pattern matching most emoji code points
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937"
    "\U00010000-\U0010ffff"
    "\u2640-\u2642"
    "\u2600-\u2B55"
    "\u200d"
    "\u23cf"
    "\u23e9"
    "\u231a"
    "\ufe0f"
    "\u3030"
    "]+",
    flags=re.UNICODE,
)


def extract_emojis(text):
    """
    Extract all emojis from text and compute their sentiment scores.

    Returns:
        emojis_found: list of emoji characters
        scores:       list of float scores
        text_no_emoji: text with emojis removed
    """
    emojis_found = []
    scores = []

    for match in _EMOJI_PATTERN.finditer(text):
        emoji_char = match.group()
        # Some matches may contain multiple emoji; iterate chars
        for ch in emoji_char:
            if ch in EMOJI_LEXICON:
                emojis_found.append(ch)
                scores.append(EMOJI_LEXICON[ch])
            elif unicodedata.category(ch).startswith("So"):
                # Symbol, Other — likely emoji not in our dict; neutral
                emojis_found.append(ch)
                scores.append(0.0)

    text_no_emoji = _EMOJI_PATTERN.sub(" ", text)
    return emojis_found, scores, text_no_emoji


# ──────────────────────────────────────────────────────────────────────────────
# 3. PUNCTUATION EMPHASIS ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

def analyze_punctuation(text):
    """
    Analyze punctuation patterns for intensity signals.

    Returns:
        intensity_multiplier: float ≥ 1.0
        has_question_excl:    bool
        has_ellipsis:         bool
    """
    intensity = 1.0

    # Count exclamation marks
    excl_count = text.count("!")
    if excl_count >= 3:
        intensity *= PUNCTUATION_RULES["triple_plus_exclamation_boost"]
    elif excl_count == 2:
        intensity *= PUNCTUATION_RULES["double_exclamation_boost"]
    elif excl_count == 1:
        intensity *= PUNCTUATION_RULES["single_exclamation_boost"]

    # Cap intensity
    intensity = min(intensity, PUNCTUATION_RULES["max_exclamation_boost"])

    # ?! pattern (rhetorical intensifier)
    has_question_excl = bool(re.search(r"[?!]{2,}", text) and "?" in text and "!" in text)
    if has_question_excl:
        intensity *= PUNCTUATION_RULES["question_exclamation_boost"]

    # Ellipsis dampening
    has_ellipsis = "..." in text or "…" in text
    if has_ellipsis:
        intensity *= PUNCTUATION_RULES["ellipsis_dampen"]

    return intensity, has_question_excl, has_ellipsis


# ──────────────────────────────────────────────────────────────────────────────
# 4. ALL-CAPS & ELONGATION DETECTION
# ──────────────────────────────────────────────────────────────────────────────

def detect_caps_and_elongation(tokens_original):
    """
    For each token (before lowercasing), detect:
      - ALL CAPS (len ≥ 2 and all uppercase letters)
      - Elongation (3+ repeated chars, e.g., "soooo", "greaaaat")

    Args:
        tokens_original: list of tokens before lowering

    Returns:
        caps_mask:       list[bool]
        elongation_mask: list[bool]
        normalized:      list[str] (lowered, elongation compressed)
    """
    caps_mask = []
    elongation_mask = []
    normalized = []

    for tok in tokens_original:
        # ALL CAPS check
        is_caps = len(tok) >= 2 and tok.isalpha() and tok.isupper()
        caps_mask.append(is_caps)

        # Elongation check: 3+ of same char in a row
        has_elong = bool(re.search(r"(.)\1{2,}", tok, re.IGNORECASE))
        elongation_mask.append(has_elong)

        # Normalize: lowercase + compress elongation
        norm = tok.lower()
        if has_elong:
            norm = re.sub(r"(.)\1{2,}", r"\1\1", norm)  # keep max 2
        normalized.append(norm)

    return caps_mask, elongation_mask, normalized


# ──────────────────────────────────────────────────────────────────────────────
# 5. NEGATION SCOPE MARKING
# ──────────────────────────────────────────────────────────────────────────────

def mark_negation_scope(tokens):
    """
    Mark tokens that fall within the scope of a negation word.

    Algorithm:
      1. When a negation word is encountered, open a negation window.
      2. The window spans up to NEGATION_SCOPE_WINDOW tokens.
      3. The window closes early if a scope terminator is hit.

    Args:
        tokens: list[str] (lowercased)

    Returns:
        negation_mask: list[bool] (True if token is under negation)
    """
    negation_mask = [False] * len(tokens)
    i = 0

    while i < len(tokens):
        tok = tokens[i]

        if tok in NEGATION_WORDS:
            # Open negation scope
            j = i + 1
            scope_count = 0
            while j < len(tokens) and scope_count < NEGATION_SCOPE_WINDOW:
                if tokens[j] in NEGATION_SCOPE_TERMINATORS:
                    break
                negation_mask[j] = True
                scope_count += 1
                j += 1
            i = j  # skip ahead past scope
        else:
            i += 1

    return negation_mask


def build_negation_compound_text(tokens, negation_mask):
    """
    Build text with NOT_ compound tokens for TF-IDF compatibility.

    Tokens under negation scope are prefixed with "NOT_".
    This preserves backward compatibility with your existing TF-IDF pipeline.
    """
    result = []
    for tok, neg in zip(tokens, negation_mask):
        if neg:
            result.append(f"NOT_{tok}")
        else:
            result.append(tok)
    return " ".join(result)


# ──────────────────────────────────────────────────────────────────────────────
# 6. MAIN PREPROCESSING PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def preprocess(text):
    """
    Full research-grade preprocessing pipeline.

    Pipeline:
      raw text
        → contraction expansion
        → emoji extraction
        → punctuation analysis
        → URL / mention / hashtag removal
        → tokenization (preserving original case)
        → ALL-CAPS & elongation detection
        → lowercasing + normalization
        → negation scope marking
        → bigram construction
        → NOT_ compound text (for TF-IDF)

    Args:
        text: raw input string

    Returns:
        PreprocessedResult namedtuple
    """
    if not isinstance(text, str) or len(text.strip()) == 0:
        return PreprocessedResult(
            original_text=str(text),
            cleaned_text="",
            tokens=[],
            bigrams=[],
            emoji_scores=[],
            total_emoji_score=0.0,
            negation_mask=[],
            caps_mask=[],
            elongation_mask=[],
            punctuation_intensity=1.0,
            has_question_excl=False,
            has_ellipsis=False,
            negation_compound_text="",
        )

    original = text

    # Step 1: Expand contractions and social-media shorthand
    text = expand_contractions(text)
    text = normalize_slang(text)

    # Step 2: Extract emojis (before removing special chars)
    emojis_found, emoji_scores, text = extract_emojis(text)
    total_emoji_score = sum(emoji_scores) if emoji_scores else 0.0

    # Step 3: Punctuation intensity analysis (before removing punctuation)
    punct_intensity, has_qe, has_ellipsis = analyze_punctuation(text)

    # Step 4: Clean URLs, mentions, hashtag symbols (keep hashtag text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)  # keep hashtag text

    # Step 5: Remove remaining punctuation (but keep apostrophes temporarily)
    cleaned_for_display = text
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Step 6: Tokenize (keep original case for caps detection)
    tokens_original = text.split()

    # Step 7: Detect ALL-CAPS and elongation
    caps_mask, elongation_mask, tokens_normalized = detect_caps_and_elongation(
        tokens_original
    )

    # Step 8: Negation scope marking
    negation_mask = mark_negation_scope(tokens_normalized)

    # Step 9: Build bigrams
    bigrams = []
    for i in range(len(tokens_normalized) - 1):
        bigrams.append(f"{tokens_normalized[i]} {tokens_normalized[i+1]}")

    # Step 10: Build NOT_ compound text for TF-IDF
    compound_text = build_negation_compound_text(tokens_normalized, negation_mask)

    return PreprocessedResult(
        original_text=original,
        cleaned_text=" ".join(tokens_normalized),
        tokens=tokens_normalized,
        bigrams=bigrams,
        emoji_scores=emoji_scores,
        total_emoji_score=total_emoji_score,
        negation_mask=negation_mask,
        caps_mask=caps_mask,
        elongation_mask=elongation_mask,
        punctuation_intensity=punct_intensity,
        has_question_excl=has_qe,
        has_ellipsis=has_ellipsis,
        negation_compound_text=compound_text,
    )


def preprocess_for_tfidf(text):
    """
    Lightweight preprocessor that returns a single string suitable for TF-IDF.
    Applies contraction expansion + negation compounds + lowercasing.
    """
    result = preprocess(text)
    return result.negation_compound_text


# ──────────────────────────────────────────────────────────────────────────────
# Demo / test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    test_cases = [
        "The movie is not very good!!! 😡",
        "I LOVED this film!!! Absolutely amazing 😍😍",
        "wasn't bad, but could be better...",
        "Don't watch this terrible movie 👎",
        "It's soooo gooood, I can't believe it! 🤩",
        "not bad at all, actually pretty decent 👌",
        "This is the WORST movie I've EVER seen!!!!",
        "meh, it was ok I guess 🤷",
    ]

    print("=" * 80)
    print("RESEARCH-GRADE SENTIMENT PREPROCESSING — DEMO")
    print("=" * 80)

    for text in test_cases:
        r = preprocess(text)
        print(f"\n{'─'*60}")
        print(f"Original:  {r.original_text}")
        print(f"Cleaned:   {r.cleaned_text}")
        print(f"Tokens:    {r.tokens[:10]}{'...' if len(r.tokens)>10 else ''}")
        print(f"Bigrams:   {r.bigrams[:5]}{'...' if len(r.bigrams)>5 else ''}")
        print(f"Negation:  {r.negation_mask}")
        print(f"CAPS:      {r.caps_mask}")
        print(f"Elongated: {r.elongation_mask}")
        print(f"Emoji Σ:   {r.total_emoji_score:+.1f}  ({r.emoji_scores})")
        print(f"Punct ×:   {r.punctuation_intensity:.2f}")
        print(f"TF-IDF:    {r.negation_compound_text[:80]}")
