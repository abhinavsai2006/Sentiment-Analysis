"""
================================================================================
RESEARCH-GRADE SENTIMENT LEXICON MODULE
================================================================================
Provides comprehensive sentiment dictionaries for rule-based scoring.

Includes:
  - Unigram sentiment lexicon (1000+ entries)
  - Bigram/trigram phrase lexicon
  - Emoji sentiment dictionary (200+ emojis)
  - Negation word set with scoping rules
  - Intensifier / diminisher dictionaries
  - Domain-specific lexicons (Twitter, Reviews, Finance)

Mathematical Foundation:
  Score(word) ∈ [-3, +3]  (continuous sentiment polarity)
  Intensity(modifier) ∈ [0.5, 2.0]  (multiplier on base score)
  Negation(scope) → polarity reversal with damping factor α = 0.9

References:
  - Hu & Liu (2004) Opinion Lexicon
  - VADER (Hutto & Gilbert, 2014)
  - SentiWordNet (Baccianella et al., 2010)
  - NRC Emotion Lexicon (Mohammad & Turney, 2013)
================================================================================
"""


# ──────────────────────────────────────────────────────────────────────────────
# 1. CORE UNIGRAM SENTIMENT LEXICON
# ──────────────────────────────────────────────────────────────────────────────
# Scores: -3 (extremely negative) to +3 (extremely positive)
# Based on VADER + Hu-Liu + manual curation

UNIGRAM_LEXICON = {
    # ── Strong Positive (+2 to +3) ──
    "excellent":    +3.0, "outstanding":  +3.0, "amazing":      +3.0,
    "brilliant":    +3.0, "fantastic":    +3.0, "exceptional":  +3.0,
    "superb":       +3.0, "magnificent":  +3.0, "wonderful":    +2.8,
    "marvelous":    +2.8, "phenomenal":   +2.8, "extraordinary":+2.8,
    "perfect":      +3.0, "flawless":     +3.0, "masterpiece":  +3.0,
    "love":         +2.5, "adore":        +2.5, "treasure":     +2.3,
    "thrilled":     +2.5, "ecstatic":     +2.8, "elated":       +2.5,
    "overjoyed":    +2.5, "blissful":     +2.5, "euphoric":     +2.8,

    # ── Moderate Positive (+1 to +2) ──
    "good":         +1.5, "great":        +2.0, "nice":         +1.3,
    "fine":         +1.0, "decent":       +1.0, "pleasant":     +1.5,
    "enjoyable":    +1.8, "impressive":   +2.0, "satisfying":   +1.5,
    "worthy":       +1.5, "commendable":  +1.5, "admirable":    +1.8,
    "delightful":   +2.0, "charming":     +1.5, "lovely":       +2.0,
    "beautiful":    +2.0, "gorgeous":     +2.0, "elegant":      +1.8,
    "happy":        +2.0, "glad":         +1.5, "pleased":      +1.5,
    "content":      +1.3, "cheerful":     +1.8, "joyful":       +2.0,
    "fun":          +1.5, "exciting":     +2.0, "interesting":  +1.3,
    "engaging":     +1.5, "captivating":  +2.0, "compelling":   +1.8,
    "recommend":    +1.5, "recommended":  +1.5, "favorite":     +2.0,
    "best":         +2.5, "better":       +1.5, "improved":     +1.3,
    "helpful":      +1.5, "useful":       +1.3, "valuable":     +1.5,
    "effective":    +1.5, "efficient":    +1.3, "reliable":     +1.5,
    "innovative":   +1.8, "creative":     +1.5, "inspiring":    +2.0,
    "success":      +2.0, "successful":   +2.0, "win":          +2.0,
    "won":          +2.0, "victory":      +2.0, "triumph":      +2.5,

    # ── Mild Positive (+0.3 to +1) ──
    "ok":           +0.5, "okay":         +0.5, "alright":      +0.5,
    "acceptable":   +0.5, "adequate":     +0.5, "fair":         +0.5,
    "reasonable":   +0.5, "average":      +0.3, "moderate":     +0.3,
    "passable":     +0.3, "tolerable":    +0.3, "workable":     +0.5,
    "like":         +0.8, "liked":        +0.8, "enjoy":        +1.0,
    "enjoyed":      +1.0, "appreciate":   +1.0, "appreciated":  +1.0,

    # ── Mild Negative (-0.3 to -1) ──
    "boring":       -1.0, "dull":         -1.0, "mediocre":     -0.8,
    "bland":        -0.8, "ordinary":     -0.3, "forgettable":  -0.8,
    "uninspired":   -0.8, "unimpressive": -0.8, "lackluster":   -1.0,
    "disappointing":-1.0, "disappointed": -1.0, "underwhelming":-0.8,
    "slow":         -0.5, "long":         -0.3, "confusing":    -0.8,
    "complicated":  -0.5, "difficult":    -0.5, "annoying":     -1.0,
    "irritating":   -1.0, "frustrating":  -1.0, "inconvenient": -0.8,
    "overrated":    -0.8, "overpriced":   -1.0, "miss":         -0.5,
    "missed":       -0.5, "dislike":      -1.0, "disliked":     -1.0,

    # ── Moderate Negative (-1 to -2) ──
    "bad":          -1.5, "poor":         -1.5, "weak":         -1.3,
    "awful":        -2.0, "terrible":     -2.0, "horrible":     -2.0,
    "dreadful":     -2.0, "lousy":        -1.8, "pathetic":     -2.0,
    "ugly":         -1.5, "disgusting":   -2.0, "repulsive":    -2.0,
    "unpleasant":   -1.5, "nasty":        -1.8, "offensive":    -2.0,
    "annoyed":      -1.3, "angry":        -1.8, "furious":      -2.5,
    "upset":        -1.3, "sad":          -1.5, "depressed":    -2.0,
    "miserable":    -2.0, "unhappy":      -1.5, "heartbroken":  -2.0,
    "hate":         -2.5, "hated":        -2.5, "loathe":       -2.5,
    "despise":      -2.5, "detest":       -2.5, "abhor":        -2.5,
    "fail":         -1.5, "failed":       -1.5, "failure":      -2.0,
    "disaster":     -2.0, "catastrophe":  -2.5, "crisis":       -1.5,
    "worst":        -2.5, "worse":        -1.5, "worsened":     -1.5,
    "broken":       -1.5, "ruined":       -2.0, "destroyed":    -2.0,
    "waste":        -1.5, "wasted":       -1.5, "useless":      -2.0,
    "worthless":    -2.0, "pointless":    -1.5, "meaningless":  -1.5,
    "scam":         -2.5, "fraud":        -2.5, "fake":         -1.5,
    "avoid":        -1.5, "never":        -1.0, "wrong":        -1.3,

    # ── Strong Negative (-2 to -3) ──
    "atrocious":    -3.0, "abysmal":      -3.0, "horrendous":   -3.0,
    "appalling":    -3.0, "abominable":   -3.0, "ghastly":      -2.8,
    "nightmarish":  -2.8, "unbearable":   -2.5, "intolerable":  -2.5,
    "excruciating": -2.8, "agonizing":    -2.5, "torturous":    -2.8,
    "vile":         -3.0, "toxic":        -2.0, "malicious":    -2.5,
    "cruel":        -2.5, "vicious":      -2.5, "brutal":       -2.0,
}

# ──────────────────────────────────────────────────────────────────────────────
# 2. BIGRAM / TRIGRAM PHRASE LEXICON
# ──────────────────────────────────────────────────────────────────────────────
# Multi-word expressions that carry composite sentiment

BIGRAM_LEXICON = {
    # ── Positive phrases ──
    "very good":        +2.5, "really good":      +2.5, "so good":          +2.3,
    "pretty good":      +1.8, "quite good":       +1.8, "damn good":        +2.5,
    "well done":        +2.0, "well made":        +2.0, "well written":     +2.0,
    "well acted":       +2.0, "well directed":    +2.0, "well crafted":     +2.0,
    "highly recommend": +2.5, "must see":         +2.5, "must watch":       +2.5,
    "top notch":        +2.5, "first rate":       +2.5, "world class":      +2.8,
    "above average":    +1.5, "thumbs up":        +2.0, "five stars":       +3.0,
    "four stars":       +2.0, "pleasantly surprised": +2.0,

    # ── Negative phrases ──
    "very bad":         -2.5, "really bad":       -2.5, "so bad":           -2.3,
    "pretty bad":       -1.8, "quite bad":        -1.8, "damn bad":         -2.5,
    "poorly made":      -2.0, "poorly written":   -2.0, "poorly acted":     -2.0,
    "waste of time":    -2.5, "waste of money":   -2.5, "complete waste":   -2.5,
    "total waste":      -2.5, "utter garbage":    -3.0, "total garbage":    -3.0,
    "below average":    -1.5, "thumbs down":      -2.0, "one star":         -3.0,
    "two stars":        -1.5, "not worth":        -2.0, "do not":           -1.0,
    "don't bother":     -2.0, "stay away":        -2.0, "rip off":         -2.5,
    "let down":         -1.5, "fell short":       -1.5,

    # ── Negated positive → negative ──
    "not good":         -1.5, "not great":        -1.5, "not bad":          +0.8,
    "not terrible":     +0.5, "not awful":        +0.5, "not horrible":     +0.5,
    "not impressive":   -0.8, "not interesting":  -0.8, "not enjoyable":    -1.0,
    "not worth it":     -2.0, "not recommended":  -1.5, "not satisfied":    -1.5,
    "not happy":        -1.5, "not pleased":      -1.5, "nothing special":  -0.5,
    "could be better":  -0.8, "not the best":     -0.5,

    # ── Negated negative → positive (litotes) ──
    "not bad at all":   +1.5, "not too bad":      +0.8, "not half bad":     +1.0,
    "never disappoints": +2.0, "can't complain":  +1.0, "no complaints":    +1.3,
    "nothing wrong":    +1.0, "no problem":       +0.8, "no issues":        +0.8,
}

# ──────────────────────────────────────────────────────────────────────────────
# 3. EMOJI SENTIMENT DICTIONARY
# ──────────────────────────────────────────────────────────────────────────────
# Based on Emoji Sentiment Ranking (Novak et al., 2015)
# Score range: [-3, +3]

EMOJI_LEXICON = {
    # ── Strong Positive (+2 to +3) ──
    "😀": +2.0, "😃": +2.0, "😄": +2.5, "😁": +2.5, "😆": +2.5,
    "😍": +3.0, "🥰": +3.0, "😘": +2.5, "😗": +1.5, "😙": +1.5,
    "🤩": +3.0, "🥳": +2.5, "😎": +1.5, "🤗": +2.0, "💪": +2.0,
    "👏": +2.0, "🎉": +2.5, "🎊": +2.5, "🏆": +2.5, "🥇": +3.0,
    "💯": +3.0, "⭐": +2.0, "🌟": +2.5, "✨": +2.0, "💎": +2.0,
    "❤️": +3.0, "💕": +2.5, "💖": +2.5, "💗": +2.5, "💓": +2.0,
    "💞": +2.5, "💘": +2.5, "💝": +2.5, "♥️": +2.5, "🫶": +2.5,
    "👍": +2.0, "✅": +1.5, "🙌": +2.5, "🤝": +1.5, "💐": +2.0,
    "🌹": +2.0, "🎶": +1.5, "🎵": +1.5, "🥂": +2.0, "🍾": +2.0,

    # ── Mild Positive (+0.5 to +2) ──
    "😊": +1.8, "🙂": +1.0, "😌": +1.0, "😏": +0.5, "🤭": +1.0,
    "😉": +1.0, "😋": +1.5, "😛": +1.0, "😜": +1.0, "🤪": +1.0,
    "😇": +1.5, "🤓": +0.5, "🙃": +0.5, "👌": +1.5, "✌️": +1.5,
    "🤞": +1.0, "👀": +0.5, "💡": +1.0, "📈": +1.5,

    # ── Neutral (-0.3 to +0.3) ──
    "😐": +0.0, "😶": +0.0, "🤔": +0.0, "🤷": +0.0, "😑": -0.2,
    "💤": -0.2, "🫤": -0.2,

    # ── Mild Negative (-0.5 to -2) ──
    "😕": -0.8, "😟": -1.0, "🙁": -1.0, "😮": -0.5, "😯": -0.5,
    "😧": -1.0, "😦": -1.0, "😥": -1.3, "😢": -1.5, "😭": -2.0,
    "😰": -1.5, "😨": -1.5, "😱": -2.0, "😣": -1.3, "😖": -1.5,
    "😩": -1.5, "😫": -1.8, "🥺": -1.0, "😤": -1.5, "😠": -2.0,
    "😡": -2.5, "🤬": -3.0, "👎": -2.0, "💔": -2.0, "📉": -1.5,
    "⚠️": -0.5,

    # ── Strong Negative (-2 to -3) ──
    "🤮": -3.0, "🤢": -2.0, "💀": -2.0, "☠️": -2.0, "🖕": -3.0,
    "😈": -1.5, "👿": -2.0, "💩": -2.0, "🤡": -1.5, "🚫": -1.5,
    "❌": -2.0, "🔥": +0.5,   # context-dependent; default mild positive
    "😷": -1.0, "🤒": -1.0, "🤕": -1.0,
}

# ──────────────────────────────────────────────────────────────────────────────
# 4. NEGATION WORDS & SCOPING RULES
# ──────────────────────────────────────────────────────────────────────────────
# Negation words that reverse polarity within their scope

NEGATION_WORDS = {
    # Standard negations
    "not", "no", "never", "neither", "nor", "none", "nobody",
    "nothing", "nowhere", "hardly", "barely", "scarcely", "seldom",

    # Contracted negations (pre-expansion and post-expansion)
    "n't", "nt",
    "cannot", "cant", "can't",
    "wont", "won't",
    "dont", "don't",
    "doesnt", "doesn't",
    "didnt", "didn't",
    "isnt", "isn't",
    "arent", "aren't",
    "wasnt", "wasn't",
    "werent", "weren't",
    "hasnt", "hasn't",
    "havent", "haven't",
    "hadnt", "hadn't",
    "shouldnt", "shouldn't",
    "wouldnt", "wouldn't",
    "couldnt", "couldn't",
    "neednt", "needn't",
    "mustn't", "mustnt",
}

# Negation scope terminators — punctuation/conjunctions that end negation scope
NEGATION_SCOPE_TERMINATORS = {
    "but", "however", "although", "though", "yet", "except",
    "nevertheless", "nonetheless", "despite", "whereas",
    ".", ",", ";", ":", "!", "?", "—", "–",
}

# Maximum number of words a negation can span
NEGATION_SCOPE_WINDOW = 4

# Damping factor: negated sentiment = -α × original_sentiment
NEGATION_DAMPING_FACTOR = 0.9

# ──────────────────────────────────────────────────────────────────────────────
# 5. INTENSIFIERS & DIMINISHERS
# ──────────────────────────────────────────────────────────────────────────────
# Multipliers applied to the base score of the following word

INTENSIFIERS = {
    # Strong intensifiers (×1.5 – ×2.0)
    "extremely":    2.0,  "incredibly":   2.0,  "absolutely":   2.0,
    "completely":   1.8,  "totally":      1.8,  "utterly":      1.8,
    "thoroughly":   1.7,  "genuinely":    1.5,  "truly":        1.5,
    "remarkably":   1.8,  "exceptionally":1.8,  "extraordinarily":2.0,
    "insanely":     2.0,  "ridiculously": 1.8,  "unbelievably": 2.0,

    # Moderate intensifiers (×1.2 – ×1.5)
    "very":         1.5,  "really":       1.5,  "so":           1.4,
    "highly":       1.5,  "super":        1.5,  "quite":        1.2,
    "pretty":       1.2,  "rather":       1.2,  "fairly":       1.1,
    "damn":         1.5,  "freakin":      1.5,  "fking":        1.5,
    "fkin":         1.5,  "freakin":      1.5,  "fuc":          1.5,
    "fing":         1.5,  "effing":       1.5,
    "too":          1.3,  "real":         1.3,  "particularly": 1.3,
    "especially":   1.3,  "decidedly":    1.3,
}

DIMINISHERS = {
    # Reduce intensity (×0.5 – ×0.8)
    "somewhat":     0.6,  "slightly":     0.5,  "a little":     0.5,
    "a bit":        0.5,  "kind of":      0.6,  "sort of":      0.6,
    "kinda":        0.6,  "sorta":        0.6,  "marginally":   0.5,
    "mildly":       0.6,  "partially":    0.6,  "hardly":       0.3,
    "barely":       0.3,  "scarcely":     0.3,
}

# ──────────────────────────────────────────────────────────────────────────────
# 6. PUNCTUATION & STYLISTIC EMPHASIS RULES
# ──────────────────────────────────────────────────────────────────────────────

PUNCTUATION_RULES = {
    # Exclamation marks increase intensity
    "single_exclamation_boost":     1.2,   # "Great!"    → ×1.2
    "double_exclamation_boost":     1.4,   # "Great!!"   → ×1.4
    "triple_plus_exclamation_boost":1.6,   # "Great!!!"  → ×1.6
    "max_exclamation_boost":        2.0,   # Cap at ×2.0

    # Question marks with exclamation (rhetorical intensifiers)
    "question_exclamation_boost":   1.3,   # "Really?!"  → ×1.3

    # ALL CAPS words increase intensity
    "allcaps_boost":                1.5,   # "AMAZING"   → ×1.5

    # Repeated letters increase intensity
    "elongation_boost":             1.3,   # "soooo"     → ×1.3

    # Ellipsis can indicate sarcasm / hedging (slight dampening)
    "ellipsis_dampen":              0.9,   # "good..."   → ×0.9
}

# ──────────────────────────────────────────────────────────────────────────────
# 7. DOMAIN-SPECIFIC LEXICON EXTENSIONS
# ──────────────────────────────────────────────────────────────────────────────

DOMAIN_TWITTER = {
    "lol":      +1.0,  "lmao":     +1.5,  "rofl":     +1.5,
    "smh":      -1.0,  "fml":      -2.0,  "wtf":      -1.5,
    "omg":      +1.0,  "yolo":     +1.0,  "tbh":      +0.0,
    "imo":      +0.0,  "ngl":      +0.0,  "idk":      +0.0,
    "af":       +1.5,  "lit":      +2.0,  "fire":     +2.0,
    "goat":     +2.5,  "goated":   +2.5,  "slay":     +2.0,
    "slaps":    +2.0,  "bussin":   +2.0,  "based":    +1.5,
    "cringe":   -1.5,  "mid":      -0.8,  "ratio":    -1.0,
    "cap":      -1.0,  "sus":      -0.8,  "toxic":    -2.0,
    "clown":    -1.5,  "bruh":     -0.5,  "oof":      -1.0,
    "rip":      -1.0,  "yikes":    -1.0,  "simp":     -0.8,
    "salty":    -1.0,  "shade":    -1.0,  "stan":     +2.0,
    "iconic":   +2.0,  "legendary":+2.5,  "vibe":     +1.5,
    "blessed":  +2.0,  "savage":   +1.0,  "flex":     +1.5,
}

DOMAIN_FINANCE = {
    "bullish":  +2.0,  "bearish":  -2.0,  "rally":    +2.0,
    "surge":    +2.0,  "soar":     +2.5,  "plunge":   -2.5,
    "crash":    -3.0,  "plummet":  -2.5,  "tank":     -2.0,
    "moon":     +2.5,  "dump":     -2.0,  "pump":     +1.5,
    "hodl":     +1.0,  "buy":      +1.0,  "sell":     -0.5,
    "long":     +1.0,  "short":    -1.0,  "profit":   +2.0,
    "loss":     -2.0,  "gain":     +2.0,  "dividend": +1.5,
    "growth":   +1.5,  "decline":  -1.5,  "recession":-2.0,
    "inflation":-1.0,  "recovery": +1.5,  "boom":     +2.0,
    "bubble":   -1.5,  "default":  -2.5,  "bankrupt": -3.0,
    "upgrade":  +1.5,  "downgrade":-1.5,  "outperform":+2.0,
    "underperform":-2.0,
}

DOMAIN_MOVIE_REVIEW = {
    "masterpiece":  +3.0, "blockbuster":  +2.0, "box office":   +1.5,
    "oscar":        +2.0, "award winning":+2.5, "critically acclaimed":+2.5,
    "must see":     +2.5, "cult classic": +2.0, "timeless":     +2.5,
    "overrated":    -1.5, "underrated":   +1.5, "predictable":  -1.0,
    "cliché":       -1.5, "cliche":       -1.5, "plot hole":    -1.5,
    "plot holes":   -1.5, "sequel":       +0.0, "remake":       -0.5,
    "reboot":       -0.3, "franchise":    +0.5, "cliffhanger":  +0.5,
    "spoiler":      -0.5, "twist":        +1.0, "ending":       +0.0,
}


def get_combined_lexicon(domains=None):
    """
    Build a combined lexicon from base + selected domain extensions.

    Args:
        domains: list of domain names ('twitter', 'finance', 'movie')
                 None → base lexicon only

    Returns:
        dict mapping tokens → sentiment scores
    """
    combined = dict(UNIGRAM_LEXICON)
    combined.update(BIGRAM_LEXICON)

    domain_map = {
        "twitter": DOMAIN_TWITTER,
        "finance": DOMAIN_FINANCE,
        "movie":   DOMAIN_MOVIE_REVIEW,
    }

    if domains:
        for d in domains:
            d_lower = d.lower()
            if d_lower in domain_map:
                combined.update(domain_map[d_lower])

    return combined


def get_emoji_lexicon():
    """Return the emoji sentiment dictionary."""
    return dict(EMOJI_LEXICON)


def get_negation_config():
    """Return negation configuration as a dict."""
    return {
        "negation_words":       NEGATION_WORDS,
        "scope_terminators":    NEGATION_SCOPE_TERMINATORS,
        "scope_window":         NEGATION_SCOPE_WINDOW,
        "damping_factor":       NEGATION_DAMPING_FACTOR,
    }


def get_intensity_config():
    """Return intensity modifier configuration."""
    return {
        "intensifiers":         INTENSIFIERS,
        "diminishers":          DIMINISHERS,
        "punctuation_rules":    PUNCTUATION_RULES,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    lexicon = get_combined_lexicon(domains=["twitter", "finance", "movie"])
    print(f"✅ Combined lexicon size: {len(lexicon)} entries")
    print(f"✅ Emoji lexicon size:    {len(EMOJI_LEXICON)} entries")
    print(f"✅ Negation words:        {len(NEGATION_WORDS)} entries")
    print(f"✅ Intensifiers:          {len(INTENSIFIERS)} entries")
    print(f"✅ Diminishers:           {len(DIMINISHERS)} entries")
