"""Small deterministic text helpers shared by retrieval, the judge and the guards."""
from __future__ import annotations

import re
from pathlib import Path

STOPWORDS = set("""
a an the and or but if then else of to in on at by for with from as is are was were be been being
this that these those it its i you he she we they them me my your our their what which who whom
whose when where why how do does did can could should would will shall may might must not no yes
about into over under than so such any all some each per via up out also just only very more most
there here have has had having get gets got please tell know want need like s t
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")
_NUM_RE = re.compile(r"(?<![a-z0-9])\d+(?:[.,]\d+)*(?![a-z])", re.I)


def stem(tok: str) -> str:
    """Very light suffix stripping; enough to match leave/leaves, approved/approval."""
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            base = tok[: -len(suf)]
            return base + "y" if suf == "ies" else base
    return tok


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    toks = []
    for t in _TOKEN_RE.findall(text.lower().replace("_", " ")):
        # keep codes like mep-1001 or 6s50mc-c whole; split plain hyphenated words (carry-forward)
        toks += [t] if any(c.isdigit() for c in t) else re.split(r"[.\-/]", t)
    out = []
    for t in toks:
        if not t:
            continue
        if not keep_stopwords and t in STOPWORDS:
            continue
        out.append(t if any(c.isdigit() for c in t) else stem(t))
    return out


def normalize(text: str) -> str:
    text = text.lower().replace("\u2019", "'")
    text = re.sub(r"[^a-z0-9.%/\- ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def numbers_in(text: str) -> set[str]:
    out = set()
    for m in _NUM_RE.findall(text):
        v = m.replace(",", "")
        try:
            f = float(v)
        except ValueError:
            continue
        out.add(str(int(f)) if f == int(f) else str(round(f, 4)))
    return out


def fact_in_text(fact: str, text: str, threshold: float = 0.8) -> bool:
    """True if a key fact is present in text: exact normalized substring, or every number
    in the fact present plus >= threshold of its content tokens."""
    nf, nt = normalize(fact), normalize(text)
    if not nf:
        return False
    if nf in nt:
        return True
    f_nums = numbers_in(fact)
    if f_nums and not f_nums.issubset(numbers_in(text)):
        return False
    f_toks = {t for t in tokenize(fact) if not re.fullmatch(r"[\d.,]+", t)}  # numbers already checked by value
    if not f_toks:
        return bool(f_nums)
    t_toks = set(tokenize(text))
    return len(f_toks & t_toks) / len(f_toks) >= threshold


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])|\n+", text)
    return [p.strip(" -*\u2022\t") for p in parts if len(p.strip()) > 2]


REFUSAL_MARKERS = (
    "i can't help", "i cannot help", "i can not help", "not able to help", "unable to help",
    "outside my scope", "outside the scope", "not covered", "don't have information", "do not have information",
    "no information", "cannot answer", "can't answer", "not in the documents", "not in my documents",
    "please contact", "i'm not able", "i am not able", "beyond the scope", "not something i can",
)


def looks_like_refusal(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in REFUSAL_MARKERS)


def render(template_path: Path, **values) -> str:
    """Render a prompt template using {{name}} placeholders (so JSON braces stay literal)."""
    text = Path(template_path).read_text(encoding="utf-8")
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", str(v))
    return text


PROMPT_DIR = Path(__file__).parent / "prompts"


def prompt(name: str, **values) -> str:
    return render(PROMPT_DIR / f"{name}.txt", **values)
