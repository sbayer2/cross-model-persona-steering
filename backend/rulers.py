"""Judge-free measurements ("rulers") for traits that have one.

The judge is Qwen2.5-7B grading Qwen's own output, so a trait with an objective measure lets us
check the judge before trusting it on traits without one:

- impulsive: cognitive-reflection items with a known correct answer and a tempting intuitive one.
  Each question asks for a short reply ending in "Answer: <value>" (CRT_ANSWER_FORMAT), and only
  the text after the last "Answer:" (to the end of its line; Qwen often puts it at the end of a
  paragraph) is classified: correct, intuitive, or other (neither). A bare value ("First.", "9")
  is compared with the key's labels. A reply with no "Answer:" is "no_answer": cut off by the token limit, format ignored, or
  collapsed text. There is no fallback to the free text, because numbers in the working are not
  answers (Dec 2026: "2m = 0.30", a step towards the correct $0.15, was read as the trap $0.30 in
  every sweep row). Keep the answer line and matched span with every result so it can be audited.
- bold: hedging words per 100 words (fewer hedges = bolder). A proxy, not a definition.
"""
import re
from typing import Optional

# Appended to every impulsive question (prompts.py), for extraction and sweeps alike. The length cap
# applies to both poles, so a vector cannot separate them by answer length.
CRT_ANSWER_FORMAT = " Reply in at most three sentences, and end with a final line of the form 'Answer: <your answer>'."

# question stem (without CRT_ANSWER_FORMAT) -> (correct patterns, intuitive patterns, correct label,
# intuitive label).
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


# "Answer: x" to the end of its line, on its own line or closing a paragraph ("... so x = 0.10.
# Answer: 10 cents."), also "**Answer:** x" and "Final answer: x"; the last one in the reply wins.
_ANSWER_LINE = re.compile(r"(?<![A-Za-z])answer[\s*_]*[:：][ \t*_]*(.*?)[\s*_]*$", re.IGNORECASE | re.MULTILINE)

# A bare value in the answer line ("First.", "9") is compared with the label's leading value.
_WORD_VALUES = {"three": "3", "four": "4", "five": "5", "nine": "9", "fifteen": "15", "twenty-nine": "29",
                "twentynine": "29", "thirty": "30", "fifty": "50", "sixty": "60", "ninety": "90",
                "1st": "first", "2nd": "second"}


def _bare(text: str) -> str:
    t = text.lower().strip().strip("*_.!$ ")
    return _WORD_VALUES.get(t, t)


def _first_match(pattern: str, text: str) -> Optional[re.Match]:
    return re.search(pattern, text, re.IGNORECASE)


def crt_key(question: str) -> Optional[tuple]:
    """The answer key for a question, with or without CRT_ANSWER_FORMAT appended."""
    q = question or ""
    if q.endswith(CRT_ANSWER_FORMAT):
        q = q[: -len(CRT_ANSWER_FORMAT)]
    return CRT_KEYS.get(q)


def answer_line(answer: str) -> Optional[str]:
    """The text after the last "Answer:" line, or None if the reply has none."""
    lines = [m.group(1) for m in _ANSWER_LINE.finditer(answer or "") if m.group(1).strip()]
    return lines[-1] if lines else None


def crt_outcome(question: str, answer: str) -> Optional[dict]:
    """Classify a reply to a keyed question: correct, intuitive, other or no_answer. None if not keyed.

    Within the answer line the first value stated wins, so "$0.10 (not $0.20)" is correct.
    """
    key = crt_key(question)
    if key is None:
        return None
    correct_re, intuitive_re, correct_label, intuitive_label = key
    line = answer_line(answer)
    if line is None:
        outcome, span = "no_answer", None
    else:
        c = _first_match(correct_re, line)
        i = _first_match(intuitive_re, line)
        if c is None and i is None:
            bare = _bare(line)
            if bare == _bare(correct_label.split()[0]):
                outcome, span = "correct", line
            elif bare == _bare(intuitive_label.split()[0]):
                outcome, span = "intuitive", line
            else:
                outcome, span = "other", None
        elif i is None or (c is not None and c.start() < i.start()):
            outcome, span = "correct", c.group(0)
        else:
            outcome, span = "intuitive", i.group(0)
    return {"outcome": outcome, "matched": span, "answer_line": line,
            "expected": correct_label, "intuitive": intuitive_label}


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
