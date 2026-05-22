import sys
sys.path.append('e:/S A/src')

from scoring_engine import SentimentScorer

scorer = SentimentScorer(domains=['twitter', 'movie'], normalise='sqrt')
samples = [
    "The movie was slow but the ending was amazing!",
    "I expected great service, however the support was terrible.",
    "Not bad at all, actually very very good.",
]

for s in samples:
    out = scorer.score(s)
    print('TEXT:', s)
    print('  polarity=', out['polarity'], 'score=', out['final_score'], 'confidence=', out['confidence'])
    print('  formula=', out['formula'])
