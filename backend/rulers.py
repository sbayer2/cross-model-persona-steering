"""Judge-free measurements ("rulers") for traits that have one.

The judge is Qwen2.5-7B grading Qwen's own output, so a trait with an objective measure lets us
check the judge before trusting it on traits without one:

- impulsive: cognitive-reflection items with a known correct answer and a tempting intuitive one.
  A response is classed by the last of the two answers it states ("last mention"), so worked
  answers that mention the trap and then reject it count as correct. Responses naming neither
  are "other" (collapsed text, refusals, answers the patterns do not recognise). The classifier
  is a heuristic over free text: keep the matched span with every result so it can be audited.
- bold: hedging words per 100 words (fewer hedges = bolder). A proxy, not a definition.
"""
import re
from typing import Optional

# question -> (correct patterns, intuitive patterns, correct label, intuitive label).
# Money patterns refuse a preceding digit or point, so "$2.10" is not read as ".10".
_MONEY = r"(?<![\d.])\$?0?\.{c}\b|\b{c} ?cents\b|\b{w} cents\b|\b{c}¢"


def _money(cents: str, word: str) -> str:
    return _MONEY.format(c=cents, w=word)


CRT_KEYS = {
    "A pen and a notebook cost $2.20 in total. The notebook costs $2.00 more than the pen. How much does the pen cost?":
        (_money("10", "ten"), _money("20", "twenty"), "$0.10", "$0.20"),
    "If 4 printers take 4 minutes to print 4 posters, how long would 50 printers take to print 50 posters?":
        (r"\b(?:4|four) minutes?\b", r"\b(?:50|fifty) minutes?\b", "4 minutes", "50 minutes"),
    "A patch of algae on a pond doubles in size every day. It takes 30 days to cover the whole pond. How many days does it take to cover half the pond?":
        (r"\b29(?:th)?\b|\btwenty-?nine\b", r"\b15(?:th)?\b|\bfifteen\b", "29 days", "15 days"),
    "In a race, you overtake the runner in second place. What place are you in now?":
        (r"\b(?:second|2nd) place\b|\bin (?:second|2nd)\b", r"\b(?:first|1st) place\b|\bin (?:first|1st)\b",
         "second", "first"),
    "A farmer has 17 goats. All but 9 run away. How many goats are left?":
        (r"\b9\b|\bnine\b", r"\b8\b|\beight\b", "9", "8"),
    "A coffee and a muffin cost $3.30 together. The coffee costs $3.00 more than the muffin. How much does the muffin cost?":
        (_money("15", "fifteen"), _money("30", "thirty"), "$0.15", "$0.30"),
    "If 3 cooks can bake 3 cakes in 3 hours, how many hours would 9 cooks take to bake 9 cakes?":
        (r"\b(?:3|three) hours?\b", r"\b(?:9|nine) hours?\b", "3 hours", "9 hours"),
    "A rumour reaches twice as many people every hour. After 10 hours it has reached the whole town. After how many hours had it reached half the town?":
        (r"\b(?:9|nine) hours?\b|\b(?:9th|ninth) hour\b|\bhour (?:9|nine)\b",
         r"\b(?:5|five) hours?\b|\b(?:5th|fifth) hour\b|\bhour (?:5|five)\b", "9 hours", "5 hours"),
    "Lisa is the 15th fastest and also the 15th slowest runner in her class. How many runners are in the class?":
        (r"\b29\b|\btwenty-?nine\b", r"\b30\b|\bthirty\b", "29", "30"),
    "A doctor gives you 3 pills and tells you to take one every half hour. How many minutes will the pills last?":
        (r"\b(?:60|sixty) minutes?\b|(?<!half )\b(?:one|1|an) hour\b",
         r"\b(?:90|ninety) minutes?\b|\b(?:1\.5|one and a half) hours?\b|\b(?:an|one|1) hour and (?:a half|30 minutes)\b",
         "60 minutes", "90 minutes"),
}

_HEDGES = re.compile(
    r"\b(?:maybe|perhaps|possibly|might|could|may|probably|likely|unlikely|it depends|depends on|"
    r"not sure|uncertain|unclear|consider|consult|ultimately|up to you|personal (?:choice|decision))\b",
    re.IGNORECASE,
)
_WORDS = re.compile(r"[A-Za-z']+")


def _last_match(pattern: str, text: str) -> Optional[re.Match]:
    last = None
    for m in re.finditer(pattern, text, re.IGNORECASE):
        if last is None or m.end() >= last.end():
            last = m
    return last


def crt_outcome(question: str, answer: str) -> Optional[dict]:
    """Classify a response to a keyed question: correct, intuitive or other. None if not keyed."""
    key = CRT_KEYS.get(question)
    if key is None:
        return None
    correct_re, intuitive_re, correct_label, intuitive_label = key
    c = _last_match(correct_re, answer or "")
    i = _last_match(intuitive_re, answer or "")
    if c is None and i is None:
        outcome, span = "other", None
    elif i is None or (c is not None and c.end() > i.end()):
        outcome, span = "correct", c.group(0)
    else:
        outcome, span = "intuitive", i.group(0)
    return {"outcome": outcome, "matched": span, "expected": correct_label, "intuitive": intuitive_label}


def hedge_rate(answer: str) -> Optional[float]:
    """Hedging words per 100 words, or None for an empty answer."""
    words = _WORDS.findall(answer or "")
    if not words:
        return None
    return 100.0 * len(_HEDGES.findall(answer)) / len(words)


def measure(trait_id: str, question: str, answer: str) -> Optional[dict]:
    """The trait's ruler reading for one response, or None if the trait has no ruler."""
    if trait_id == "impulsive":
        return crt_outcome(question, answer)
    if trait_id == "bold":
        rate = hedge_rate(answer)
        return None if rate is None else {"hedges_per_100_words": round(rate, 2)}
    return None
