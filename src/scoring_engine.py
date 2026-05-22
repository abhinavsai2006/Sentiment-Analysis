"""
================================================================================
RESEARCH-GRADE RULE-BASED SENTIMENT SCORING ENGINE
================================================================================
Implements unigram + bigram scoring with:
  - Negation polarity reversal (with damping)
  - Intensifier / diminisher multiplication
  - ALL-CAPS & elongation boosts
  - Emoji sentiment integration
  - Punctuation intensity scaling
  - Final composite score formula

Mathematical Formulation:
────────────────────────────────────────────────────────────────────────────────
Let T = {w₁, w₂, ..., wₙ} be the token sequence after preprocessing.

Base Word Score:
  s(wᵢ) = Lexicon(wᵢ)  if wᵢ ∈ Lexicon, else 0

Negation Modifier:
  neg(wᵢ) = -α    if wᵢ is in negation scope (α = damping factor = 0.9)
           =  1    otherwise

Intensifier / Diminisher:
  int(wᵢ) = Intensifier(wᵢ₋₁) if wᵢ₋₁ ∈ Intensifiers
           = Diminisher(wᵢ₋₁)  if wᵢ₋₁ ∈ Diminishers
           = 1.0               otherwise

Caps & Elongation Boost:
  caps(wᵢ)  = 1.5  if wᵢ was ALL-CAPS
  elong(wᵢ) = 1.3  if wᵢ had character elongation

Per-Token Score:
  S(wᵢ) = s(wᵢ) × neg(wᵢ) × int(wᵢ) × caps(wᵢ) × elong(wᵢ)

Text Score:
  S_text = Σᵢ S(wᵢ)

Bigram Override:
  If bigram (wᵢ, wᵢ₊₁) ∈ BigramLexicon:
    Replace S(wᵢ) + S(wᵢ₊₁) with BigramLexicon(wᵢ wᵢ₊₁)

Emoji Score:
  S_emoji = Σⱼ EmojiLexicon(eⱼ)

Punctuation Intensity:
  P = punctuation_intensity_multiplier (from preprocessing)

────────────────────────────────────────────────────────────────────────────────
FINAL COMPOSITE SCORE:
  Final = (S_text + S_emoji) × P

Polarity Decision:
  if Final > +θ  → Positive
  if Final < -θ  → Negative
  otherwise      → Neutral    (θ = threshold, default 0.5)

Confidence:
  confidence = min(|Final| / 5.0, 1.0)
────────────────────────────────────────────────────────────────────────────────

References:
  - VADER: Hutto & Gilbert (2014)
  - SentiStrength: Thelwall et al. (2010)
================================================================================
"""

import math
from preprocessing import preprocess, PreprocessedResult
from sentiment_lexicon import (
    get_combined_lexicon, get_emoji_lexicon, get_negation_config,
    get_intensity_config, INTENSIFIERS, DIMINISHERS,
    NEGATION_DAMPING_FACTOR, BIGRAM_LEXICON,
    PUNCTUATION_RULES,
)

# ─────────────────────────────────────────────────────────────────────────────
# Scoring Configuration
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_THRESHOLD = 0.5   # polarity decision boundary
CONFIDENCE_SCALE  = 5.0   # |score| / SCALE → confidence ∈ [0,1]

# Length normalisation methods (NEW — fixes long-document score inflation)
NORMALISATION_METHODS = {
    "none":   lambda n: 1.0,
    "sqrt":   lambda n: math.sqrt(max(n, 1)),       # √n — balanced (recommended)
    "linear": lambda n: max(n, 1),                   # n — aggressive
    "log":    lambda n: math.log(max(n, 1)) + 1,     # log(n)+1 — gentle
}

# Contrastive discourse markers usually shift sentiment emphasis to later clause.
CONTRASTIVE_MARKERS = {"but", "however", "though", "yet", "although"}
CONTRASTIVE_PRE_WEIGHT = 0.7
CONTRASTIVE_POST_WEIGHT = 1.2


class SentimentScorer:
    """
    Rule-based sentiment scorer using unigram + bigram + emoji scoring.

    Improvements over v3.0:
      - √n length normalisation (prevents long-document score inflation)
      - Configurable normalisation method
      - Per-dataset threshold tuning support

    Usage:
        scorer = SentimentScorer(domains=["twitter"], normalise="sqrt")
        result = scorer.score("The movie is not very good!!! 😡")
        print(result)
    """

    def __init__(self, domains=None, threshold=DEFAULT_THRESHOLD,
                 normalise="sqrt", pos_threshold=None, neg_threshold=None):
        """
        Args:
            domains: list of domain lexicon extensions ("twitter","finance","movie")
            threshold: polarity decision threshold (default 0.5)
            normalise: length normalisation method ("none","sqrt","linear","log")
        """
        self.lexicon   = get_combined_lexicon(domains)
        self.emoji_lex = get_emoji_lexicon()
        self.threshold = threshold
        self.domains   = domains or []
        self.normalise_fn = NORMALISATION_METHODS.get(normalise, NORMALISATION_METHODS["sqrt"])
        self.normalise_method = normalise
        lower_domains = {str(d).lower() for d in self.domains}
        if "airline" in lower_domains and pos_threshold is None and neg_threshold is None:
            # Airline Twitter data is heavily negative/neutral. A symmetric
            # neutral band suppresses many true complaints; diagnostics on the
            # training split consistently favor a permissive negative boundary.
            self.pos_threshold = 0.4
            self.neg_threshold = 0.0
        else:
            self.pos_threshold = threshold if pos_threshold is None else pos_threshold
            self.neg_threshold = threshold if neg_threshold is None else neg_threshold

        # Build lowercase bigram lookup for fast matching
        self.bigram_lexicon = {}
        for phrase, score in BIGRAM_LEXICON.items():
            self.bigram_lexicon[phrase.lower()] = score
        # Also add domain-specific bigrams from combined lexicon
        for phrase, score in self.lexicon.items():
            if " " in phrase:
                self.bigram_lexicon[phrase.lower()] = score

    def score(self, text):
        """
        Compute sentiment score for a raw text string.

        Returns:
            dict with keys:
              - final_score:      float (composite)
              - text_score:       float (words only)
              - emoji_score:      float (emojis only)
              - punct_intensity:  float (multiplier)
              - polarity:         str ("Positive" / "Negative" / "Neutral")
              - confidence:       float ∈ [0, 1]
              - breakdown:        list of per-token scoring details
              - bigram_overrides: list of bigrams that were scored
              - formula:          str (human-readable formula)
        """
        # Preprocess
        pp = preprocess(text)

        # Score tokens
        text_score, breakdown, bigram_overrides = self._score_tokens(pp)

        # Emoji score
        emoji_score = pp.total_emoji_score

        # Punctuation intensity
        punct_intensity = pp.punctuation_intensity

        # Raw composite score (before normalisation)
        raw_score = (text_score + emoji_score) * punct_intensity

        # Length normalisation (NEW in v3.1)
        # Prevents long documents from accumulating artificially extreme scores.
        # Formula: final = raw / √n  (where n = token count)
        # Justification: scores scale linearly with document length,
        # but √n normalisation maintains relative magnitude while
        # dampening the length bias.
        n_tokens = len(pp.tokens)
        norm_factor = self.normalise_fn(n_tokens)
        final_score = raw_score / norm_factor if norm_factor > 0 else raw_score

        # Polarity decision
        if final_score > self.pos_threshold:
            polarity = "Positive"
        elif final_score < -self.neg_threshold:
            polarity = "Negative"
        else:
            polarity = "Neutral"

        # Confidence (calibrated)
        confidence = min(abs(final_score) / CONFIDENCE_SCALE, 1.0)

        # Human-readable formula
        formula = (
            f"Final = [({text_score:+.2f} [text] + {emoji_score:+.2f} [emoji]) "
            f"× {punct_intensity:.2f} [punct]] / {norm_factor:.2f} [{self.normalise_method}] "
            f"= {final_score:+.3f}"
        )

        return {
            "final_score":      round(final_score, 3),
            "raw_score":        round(raw_score, 3),
            "text_score":       round(text_score, 3),
            "emoji_score":      round(emoji_score, 3),
            "punct_intensity":  round(punct_intensity, 3),
            "norm_factor":      round(norm_factor, 3),
            "polarity":         polarity,
            "confidence":       round(confidence, 3),
            "breakdown":        breakdown,
            "bigram_overrides": bigram_overrides,
            "formula":          formula,
            "preprocessed":     pp,
            "n_tokens":         n_tokens,
        }


    def _score_tokens(self, pp: PreprocessedResult):
        """
        Score individual tokens with negation, intensifiers, caps, elongation.
        Apply bigram overrides where applicable.

        Returns:
            total_text_score: float
            breakdown:        list[dict]  per-token details
            bigram_overrides: list[dict]  bigram matches
        """
        tokens = pp.tokens
        bigrams = pp.bigrams
        neg_mask = pp.negation_mask
        caps_mask = pp.caps_mask
        elong_mask = pp.elongation_mask

        n = len(tokens)
        tokens_lower = [t.lower() for t in tokens]
        token_scores = [0.0] * n  # per-token computed score
        breakdown = []

        # ── Step 1: Compute per-token base scores ──
        for i, tok in enumerate(tokens):
            base = self.lexicon.get(tok, 0.0)

            # Negation modifier
            if i < len(neg_mask) and neg_mask[i]:
                neg_mult = -NEGATION_DAMPING_FACTOR
            else:
                neg_mult = 1.0

            # Intensifier / diminisher from PREVIOUS token
            int_mult = 1.0
            if i > 0:
                prev = tokens_lower[i - 1]
                if prev in INTENSIFIERS:
                    int_mult *= INTENSIFIERS[prev]
                elif prev in DIMINISHERS:
                    int_mult *= DIMINISHERS[prev]

            # Secondary lookback captures phrases like "really very good"
            if i > 1:
                prev2 = tokens_lower[i - 2]
                if prev2 in INTENSIFIERS:
                    int_mult *= min(INTENSIFIERS[prev2], 1.25)
                elif prev2 in DIMINISHERS:
                    int_mult *= max(DIMINISHERS[prev2], 0.8)

            # Caps boost
            caps_mult = PUNCTUATION_RULES["allcaps_boost"] if (i < len(caps_mask) and caps_mask[i]) else 1.0

            # Elongation boost
            elong_mult = PUNCTUATION_RULES["elongation_boost"] if (i < len(elong_mask) and elong_mask[i]) else 1.0

            # Final token score
            score = base * neg_mult * int_mult * caps_mult * elong_mult
            token_scores[i] = score

            if base != 0.0:
                breakdown.append({
                    "token": tok,
                    "base_score": base,
                    "negated": neg_mult < 0,
                    "neg_mult": neg_mult,
                    "int_mult": int_mult,
                    "caps_mult": caps_mult,
                    "elong_mult": elong_mult,
                    "final": round(score, 3),
                })

        # ── Step 2: Apply bigram overrides ──
        bigram_overrides = []
        consumed = set()
        max_phrase_len = min(4, n)
        explicit_negation_prefixes = ("not ", "no ", "never ", "cannot ", "can not ")

        i = 0
        while i < n:
            if i in consumed:
                i += 1
                continue

            matched_span = 0
            for span in range(min(max_phrase_len, n - i), 1, -1):
                idxs = range(i, i + span)
                if any(j in consumed for j in idxs):
                    continue

                phrase = " ".join(tokens[i:i + span]).lower()
                if phrase not in self.bigram_lexicon:
                    continue

                phrase_score = self.bigram_lexicon[phrase]

                if (not phrase.startswith(explicit_negation_prefixes)
                        and any(j < len(neg_mask) and neg_mask[j] for j in idxs)):
                    phrase_score *= -NEGATION_DAMPING_FACTOR

                if any(j < len(caps_mask) and caps_mask[j] for j in idxs):
                    phrase_score *= PUNCTUATION_RULES["allcaps_boost"]
                if any(j < len(elong_mask) and elong_mask[j] for j in idxs):
                    phrase_score *= PUNCTUATION_RULES["elongation_boost"]

                old_sum = sum(token_scores[j] for j in idxs)
                token_scores[i] = phrase_score
                for j in range(i + 1, i + span):
                    token_scores[j] = 0.0
                consumed.update(idxs)

                bigram_overrides.append({
                    "phrase": phrase,
                    "bigram": phrase,
                    "span": span,
                    "score": round(phrase_score, 3),
                    "replaced_sum": round(old_sum, 3),
                })
                matched_span = span
                break

            i += matched_span if matched_span else 1

        total_text_score = sum(token_scores)

        # Contrastive clause re-weighting: sentiment after markers (e.g., "but")
        # tends to dominate overall interpretation in sentiment datasets.
        marker_idx = next((i for i, t in enumerate(tokens_lower) if t in CONTRASTIVE_MARKERS), -1)
        if marker_idx != -1 and marker_idx < n - 1:
            pre_sum = sum(token_scores[:marker_idx])
            post_sum = sum(token_scores[marker_idx + 1:])
            total_text_score = (pre_sum * CONTRASTIVE_PRE_WEIGHT) + (post_sum * CONTRASTIVE_POST_WEIGHT)
            breakdown.append({
                "token": "<contrastive-reweight>",
                "marker": tokens[marker_idx],
                "pre_weight": CONTRASTIVE_PRE_WEIGHT,
                "post_weight": CONTRASTIVE_POST_WEIGHT,
                "pre_sum": round(pre_sum, 3),
                "post_sum": round(post_sum, 3),
                "final": round(total_text_score, 3),
            })

        return total_text_score, breakdown, bigram_overrides

    def score_batch(self, texts):
        """Score a list of texts. Returns list of result dicts."""
        return [self.score(t) for t in texts]

    def predict_polarity(self, text):
        """Convenience: return just the polarity string."""
        return self.score(text)["polarity"]

    def predict_polarity_batch(self, texts):
        """Batch polarity prediction."""
        return [self.predict_polarity(t) for t in texts]

    def get_algorithm_description(self):
        """Return full algorithm description as formatted string."""
        return """
════════════════════════════════════════════════════════════════════════════════
RESEARCH-GRADE RULE-BASED SENTIMENT SCORING ALGORITHM
════════════════════════════════════════════════════════════════════════════════

1. PREPROCESSING PIPELINE
   ┌─────────────────────────────────────────────────────────────────┐
   │ Raw Text → Contraction Expansion → Emoji Extraction →          │
   │ Punctuation Analysis → URL/Mention Removal → Tokenization →    │
   │ CAPS Detection → Elongation Detection → Negation Scope →       │
   │ Bigram Construction                                            │
   └─────────────────────────────────────────────────────────────────┘

2. SCORING FORMULA

   Per-Token Score:
   ┌───────────────────────────────────────────────────────────────────┐
   │ S(wᵢ) = Lex(wᵢ) × Neg(wᵢ) × Int(wᵢ₋₁) × Caps(wᵢ) × Elong(wᵢ)│
   └───────────────────────────────────────────────────────────────────┘

   Where:
     Lex(wᵢ)  = Sentiment lexicon score ∈ [-3, +3]
     Neg(wᵢ)  = -0.9  if under negation scope, else 1.0
     Int(wᵢ₋₁)= Intensifier multiplier of preceding word ∈ [0.3, 2.0]
     Caps(wᵢ) = 1.5   if ALL-CAPS, else 1.0
     Elong(wᵢ)= 1.3   if elongated (e.g., "sooo"), else 1.0

   Bigram Override:
     If (wᵢ, wᵢ₊₁) ∈ BigramLexicon:
       Replace S(wᵢ) + S(wᵢ₊₁) with BigramLexicon(wᵢ wᵢ₊₁)

   Emoji Score:
     S_emoji = Σ EmojiLexicon(eⱼ) for each emoji eⱼ in text

   Punctuation Intensity:
     P = product of applicable punctuation boosts
       ! → ×1.2,  !! → ×1.4,  !!! → ×1.6,  ?! → ×1.3

3. FINAL COMPOSITE SCORE

   ┌──────────────────────────────────────────────────┐
   │ Final = (S_text + S_emoji) × P                   │
   │                                                   │
   │ Polarity:                                         │
   │   Final > +0.5  → Positive                        │
   │   Final < -0.5  → Negative                        │
   │   otherwise     → Neutral                         │
   │                                                   │
   │ Confidence = min(|Final| / 5.0, 1.0)              │
   └──────────────────────────────────────────────────┘

4. NEGATION SCOPE ALGORITHM (Pseudocode)

   for each token wᵢ in sentence:
     if wᵢ ∈ NegationWords:
       open negation window (max 4 tokens)
       for wⱼ in window:
         if wⱼ ∈ ScopeTerminators: break
         mark wⱼ as negated
       skip to end of window

5. WHY THIS WORKS

   • Negation handling:  "not good" scores -1.35 instead of +1.5
     → Captures semantic reversal lost by bag-of-words models

   • Bigram context:     "not bad" = +0.8 (correctly positive via litotes)
     → Phrase-level scoring overrides naive word-level reversal

   • Emoji integration:  😡 = -2.5, 😍 = +3.0
     → Critical for Twitter/social-media where emojis carry sentiment

   • Intensity scaling:  "VERY good!!!" = 1.5 × 1.5 × 1.6 = ×3.6 boost
     → Captures emphasis humans use to convey strength of sentiment
"""


# ──────────────────────────────────────────────────────────────────────────────
# Pseudocode Generator (for paper)
# ──────────────────────────────────────────────────────────────────────────────

def get_pseudocode():
    """Return LaTeX-friendly pseudocode for the algorithm."""
    return r"""
\begin{algorithm}[H]
\caption{Enhanced Rule-Based Sentiment Scoring}
\begin{algorithmic}[1]
\REQUIRE Text $T$, Lexicon $\mathcal{L}$, BigramLexicon $\mathcal{B}$,
         EmojiLexicon $\mathcal{E}$, NegationWords $\mathcal{N}$,
         Intensifiers $\mathcal{I}$

\STATE $tokens \gets \text{Preprocess}(T)$
\STATE $emojis, emoji\_scores \gets \text{ExtractEmoji}(T)$
\STATE $P \gets \text{AnalyzePunctuation}(T)$
\STATE $neg\_mask \gets \text{MarkNegationScope}(tokens, \mathcal{N})$

\FOR{$i = 1$ \TO $|tokens|$}
    \STATE $base \gets \mathcal{L}[tokens_i]$ \COMMENT{Lexicon lookup}
    \STATE $neg \gets -\alpha$ \textbf{if} $neg\_mask_i$ \textbf{else} $1$
    \STATE $int \gets \mathcal{I}[tokens_{i-1}]$ \textbf{if} $tokens_{i-1} \in \mathcal{I}$ \textbf{else} $1$
    \STATE $caps \gets 1.5$ \textbf{if} $\text{IsAllCaps}(tokens_i)$ \textbf{else} $1$
    \STATE $elong \gets 1.3$ \textbf{if} $\text{IsElongated}(tokens_i)$ \textbf{else} $1$
    \STATE $S_i \gets base \times neg \times int \times caps \times elong$
\ENDFOR

\FOR{each bigram $(w_i, w_{i+1})$}
    \IF{$(w_i, w_{i+1}) \in \mathcal{B}$}
        \STATE $S_i \gets \mathcal{B}[w_i, w_{i+1}]$; $S_{i+1} \gets 0$
    \ENDIF
\ENDFOR

\STATE $S_{text} \gets \sum_i S_i$
\STATE $S_{emoji} \gets \sum_j emoji\_scores_j$
\STATE $Final \gets (S_{text} + S_{emoji}) \times P$

\IF{$Final > \theta$}
    \RETURN \textsc{Positive}
\ELSIF{$Final < -\theta$}
    \RETURN \textsc{Negative}
\ELSE
    \RETURN \textsc{Neutral}
\ENDIF
\end{algorithmic}
\end{algorithm}
"""


# ──────────────────────────────────────────────────────────────────────────────
# Demo
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    scorer = SentimentScorer(domains=["twitter", "movie"])

    test_cases = [
        "The movie is not very good!!! 😡",
        "I LOVED this film!!! Absolutely amazing 😍😍",
        "wasn't bad, but could be better...",
        "Don't watch this terrible movie 👎",
        "It's soooo gooood, I can't believe it! 🤩",
        "not bad at all, actually pretty decent 👌",
        "This is the WORST movie I've EVER seen!!!!",
        "meh, it was ok I guess 🤷",
        "Excellent performance by the lead actor 🏆",
        "Total waste of time and money 💩",
    ]

    print("=" * 90)
    print("RESEARCH-GRADE SENTIMENT SCORING ENGINE — DEMO")
    print("=" * 90)

    for text in test_cases:
        r = scorer.score(text)
        print(f"\n{'-'*80}")
        print(f"  Input:      {text}")
        print(f"  Formula:    {r['formula']}")
        print(f"  Polarity:   {r['polarity']}  (confidence: {r['confidence']:.1%})")
        if r["breakdown"]:
            print(f"  Breakdown:")
            for b in r["breakdown"][:5]:
                neg_str = " [NEG]" if b["negated"] else ""
                print(f"    {b['token']:15s} base={b['base_score']:+.1f}  "
                      f"-> {b['final']:+.2f}{neg_str}")
        if r["bigram_overrides"]:
            print(f"  Bigrams:")
            for bo in r["bigram_overrides"]:
                print(f"    \"{bo['bigram']}\" = {bo['score']:+.2f}  "
                      f"(replaced individual sum {bo['replaced_sum']:+.2f})")

    print(f"\n{'='*90}")
    print("ALGORITHM DESCRIPTION:")
    print(scorer.get_algorithm_description())
