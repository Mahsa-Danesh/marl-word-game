"""Turn a question + answer into a plain fact sentence (rule based, no LLM):

    "Is it alive?" + Yes                 -> "It is alive."
    "Does it have four legs?" + No       -> "It does not have four legs."
    "Can you eat it?" + Yes              -> "You can eat it."
    "Is the object larger than a car?" + No -> "The object is not larger than a car."

Questions that match no rule fall back to "Q? Yes." / "Q? No." (still readable for an LLM).
"""
from __future__ import annotations

import re

_AUX = {  # question start -> (affirmative verb, negative verb)
    "is": ("is", "is not"), "are": ("are", "are not"), "was": ("was", "was not"),
    "can": ("can", "cannot"), "could": ("could", "could not"), "would": ("would", "would not"),
    "will": ("will", "will not"), "should": ("should", "should not"),
    "does": (None, "does not"), "do": (None, "do not"), "has": ("has", "has not"), "have": ("have", "have not"),
}


def _third_person(verb: str) -> str:
    if verb in ("have",):
        return "has"
    if re.search(r"(s|sh|ch|x|z|o)$", verb):
        return verb + "es"
    if re.search(r"[^aeiou]y$", verb):
        return verb[:-1] + "ies"
    return verb + "s"


def to_fact(question: str, yes: bool) -> str:
    q = question.strip().rstrip("?").strip()
    m = re.match(r"^(\w+)\s+(.+)$", q)
    if not m or m.group(1).lower() not in _AUX:
        return f"{question.strip()} {'Yes' if yes else 'No'}."
    aux, rest = m.group(1).lower(), m.group(2)
    words = rest.split()
    # subject = first word ("it", "you", "people") or a noun phrase ("the object", "the secret word")
    low = [w.lower() for w in words]
    multi = next((n for n in ("the secret word", "the secret object", "the hidden word", "the object", "the word",
                              "the item", "the thing") if " ".join(low[:len(n.split())]) == n), None)
    if multi:
        k = len(multi.split())
        subj, pred = " ".join(words[:k]), words[k:]
    elif low[0] in ("it", "you", "they", "people", "this", "that", "there"):
        subj, pred = words[0], words[1:]
    elif low[0] in ("the", "a", "an", "most", "any") and len(words) > 2:
        subj, pred = " ".join(words[:2]), words[2:]
    else:
        return f"{question.strip()} {'Yes' if yes else 'No'}."
    if not pred:
        return f"{question.strip()} {'Yes' if yes else 'No'}."
    pos, neg = _AUX[aux]
    plural = subj.lower() in ("you", "they", "people")
    if aux in ("does", "do"):
        verb, tail = pred[0], " ".join(pred[1:])
        if yes:
            v = verb if (aux == "do" or plural) else _third_person(verb)
            body = f"{subj} {v} {tail}".strip()
        else:
            body = f"{subj} {neg} {verb} {tail}".strip()
    else:
        body = f"{subj} {pos if yes else neg} {' '.join(pred)}".strip()
    return body[0].upper() + body[1:] + "."


def facts_text(pairs) -> str:
    """pairs: [(question, yes_bool), ...] -> one fact per line."""
    return "\n".join(f"- {to_fact(q, a)}" for q, a in pairs)
