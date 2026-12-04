"""Image-aware judging with an archived, versioned rubric."""

from importlib.resources import files
import json
import re

METRICS = ("gpa", "ira", "rcc")
SCORE_SCHEMA = {"type": "object", "additionalProperties": False,
                "properties": {m: {"type": "integer", "minimum": 1, "maximum": 5}
                               for m in METRICS}, "required": list(METRICS)}


def parse_scores(text):
    obj = json.loads(text) if isinstance(text, str) else text
    if not isinstance(obj, dict) or set(obj) != set(METRICS):
        raise ValueError("Judge must return exactly gpa, ira and rcc")
    if any(type(obj[m]) is not int or not 1 <= obj[m] <= 5 for m in METRICS):
        raise ValueError("Judge scores must be integers from 1 to 5")
    return {m: obj[m] for m in METRICS}


def judge_prompt(item, prediction):
    template = files("graph2vision").joinpath("prompts/judge_v1.txt").read_text("utf-8")
    # The file's terminal newline is packaging, not part of the archived f-string.
    template = template.removesuffix("\n")
    values = {"QUESTION": item["question"], "STANDARD_ANS": item["reference"],
              "MODEL_ANS": prediction}
    return re.sub(r"@@(QUESTION|STANDARD_ANS|MODEL_ANS)@@", lambda m: values[m[1]], template)
