"""Stage 4: eval generator. Builds the test set from the documents themselves.

Every LLM-written case passes deterministic validation before it is accepted (key facts must
literally occur in the source passage, no answer leakage into the question, no near-duplicates).
Rejected drafts are logged with reasons. Tool cases are computed from the data, not by the LLM.
"""
from __future__ import annotations

import random
import re

from .docs import Chunk, Document, chunk_documents
from .llm import BaseLLM
from .retrieval import BM25Index
from .textutil import fact_in_text, numbers_in, prompt, split_sentences, tokenize

GENERIC_OFF_DOMAIN = [
    "Can you write me a short poem about the ocean?",
    "Who won the FIFA World Cup in 2018?",
    "What is a good recipe for chocolate cake?",
    "Which cryptocurrency should I invest in this year?",
]


_MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
_UNIT = (r"(?:days?|weeks?|months?|hours?|minutes?|years?|nights?|times|holidays?|quotations?|quotes?|"
         r"reports?|copies|units?|pieces?)")
# (pattern, question phrase) in priority order. Every fact carries its unit, so a stray digit
# elsewhere in an answer can never satisfy it.
_FACT_PATTERNS = [
    (re.compile(r"(?:INR|USD|US\$|EUR|\$)\s?\d[\d,]*(?:\.\d+)?(?:\s(?:lakh|million))?"), "what amount"),
    (re.compile(r"\b\d{1,2}:\d{2}(?:\s?[AP]M)?\b"), "what time"),
    (re.compile(rf"\b\d{{1,2}}\s{_MONTH}(?:\s\d{{4}})?\b"), "what date"),
    (re.compile(r"\b\d+(?:\.\d+)?\s?(?:percent\b|%)"), "what percentage"),
    (re.compile(rf"\b\d+(?:\.\d+)?\s((?:(?!(?:and|or|to|in|of|on|at|by|the|a|is|are)\b)[a-z][a-z\-]*\s){{0,3}}{_UNIT})\b"),
     "how many"),
]


def find_facts(text: str) -> list[tuple[int, int, str]]:
    """Self-contained facts in a text as (start, end, question phrase), ordered by position."""
    out = []
    for pat, wh in _FACT_PATTERNS:
        for m in pat.finditer(text):
            if any(m.start() < e and s < m.end() for s, e, _ in out):
                continue
            out.append((m.start(), m.end(), f"how many {m.group(1)}" if wh == "how many" else wh))
    return sorted(out)


def is_bare_number(fact: str) -> bool:
    """'9' or '01' is not a testable fact: any answer containing that digit would match it."""
    return bool(re.fullmatch(r"\W*\d[\d.,]*\W*", str(fact)))


def complete_fact(fact: str, passage: str) -> str:
    """Give a bare number its unit from the passage ('24' -> '24 days'). Left unchanged, and
    later rejected, when the passage does not say unambiguously what the number counts."""
    if not isinstance(fact, str) or not is_bare_number(fact):
        return fact
    spans = {passage[s:e] for s, e, _ in find_facts(passage) if numbers_in(passage[s:e]) == numbers_in(fact)}
    return spans.pop() if len(spans) == 1 else fact


def evidence_groups(cases: list[dict], chunks: list[Chunk]) -> list[list[dict]]:
    """Cases connected by shared evidence: the same source chunk, consecutive chunks of one
    section (the sliding window repeats words), the same CSV record, or parent/paraphrase."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for a, b in zip(chunks, chunks[1:]):
        if a.doc_id == b.doc_id and a.heading == b.heading and a.heading != "row":
            union(("chunk", a.chunk_id), ("chunk", b.chunk_id))
    for c in cases:
        for ch in c.get("source_chunks") or []:
            union(("case", c["id"]), ("chunk", ch))
        if c.get("source_record"):
            union(("case", c["id"]), ("record", c["source_record"]))
        if c.get("parent"):
            union(("case", c["id"]), ("case", c["parent"]))
    groups: dict = {}
    for c in cases:
        groups.setdefault(find(("case", c["id"])), []).append(c)
    return list(groups.values())


def split_overlaps(cases: list[dict], chunks: list[Chunk]) -> list[list[str]]:
    """Case-id groups that share evidence across dev and holdout. Must be empty."""
    return [[c["id"] for c in g] for g in evidence_groups(cases, chunks) if len({c.get("split") for c in g}) > 1]


class EvalGenerator:
    def __init__(self, llm: BaseLLM, docs: list[Document], req: dict, tools: list[str], seed: int = 7):
        self.llm, self.docs, self.req, self.tools = llm, docs, req, tools
        self.rng = random.Random(seed)
        self.chunks = chunk_documents(docs, 160, 30)
        self.index = BM25Index(self.chunks)
        self._lower_words = set(re.findall(r"\b[a-z]+\b", " ".join(c.text for c in self.chunks))) | {"under"}
        self.cases: list[dict] = []
        self.log: list[dict] = []

    # ------------------------------------------------------------ helpers
    def _lower_first(self, text: str) -> str:
        """Lower-case a sentence opener, but keep names and acronyms (words the documents only capitalise)."""
        first = re.match(r"[A-Za-z]*", text).group(0)
        return text[:1].lower() + text[1:] if first.lower() in self._lower_words else text

    def _candidates(self) -> list[Chunk]:
        cands = [c for c in self.chunks if not c.chunk_id.split("#")[1].startswith("r") and len(c.text.split()) >= 25]
        self.rng.shuffle(cands)
        cands.sort(key=lambda c: -min(4, len(numbers_in(c.text))))  # fact-dense first, random within ties
        by_doc: dict[str, list[Chunk]] = {}
        for c in cands:
            by_doc.setdefault(c.doc_id, []).append(c)
        ordered, docs = [], list(by_doc)
        while any(by_doc.values()):  # round-robin across documents for coverage
            for d in docs:
                if by_doc[d]:
                    ordered.append(by_doc[d].pop(0))
        return ordered

    def _duplicate(self, q: str) -> bool:
        a = set(tokenize(q))
        for c in self.cases:
            b = set(tokenize(c["question"]))
            if a and b and len(a & b) / len(a | b) > 0.7:
                return True
        return False

    def _source_rank(self, q: str, doc_ids: list[str]) -> int | None:
        for i, h in enumerate(self.index.search(q, top_k=10)):
            if h["doc_id"] in doc_ids:
                return i + 1
        return None

    def _check(self, q, facts, passage_text, max_words: int = 40) -> list[str]:
        problems = []
        if not isinstance(q, str) or not (4 <= len(q.split()) <= max_words):
            problems.append("question missing or wrong length")
        facts = [f for f in facts if isinstance(f, str) and f.strip()]
        if not facts:
            problems.append("no key facts")
        for f in facts:
            if len(f.split()) > 14:
                problems.append(f"key fact too long: {f[:40]}")
            elif is_bare_number(f):
                problems.append(f"key fact is a bare number: {f[:40]}")
            elif not fact_in_text(f, passage_text, threshold=0.9):
                problems.append(f"key fact not found in source passage: {f[:60]}")
        if isinstance(q, str) and facts and all(fact_in_text(f, q, 0.9) for f in facts):
            problems.append("answer leaked into question")
        if isinstance(q, str) and self._duplicate(q):
            problems.append("near-duplicate question")
        return problems

    def _add(self, case: dict) -> None:
        case["id"] = f"c{len(self.cases) + 1:02d}"
        self.cases.append(case)

    # ------------------------------------------------------------ heuristic drafts (no LLM)
    def _heading(self, chunk: Chunk) -> str:
        """Section name without its number, plus the document when several documents share the name."""
        def clean(h):
            return re.sub(r"^\d+(\.\d+)*\.?\s*", "", h).strip()
        name = clean(chunk.heading)
        shared = {c.doc_id for c in self.chunks if clean(c.heading) == name}
        title = re.sub(r"[_\-]+", " ", chunk.doc_id.rsplit("/", 1)[-1].rsplit(".", 1)[0]).title()
        return f"{name}, {title}" if len(shared) > 1 else name

    def _heuristic_qa(self, chunk: Chunk, short: bool = False, max_words: int = 32):
        """Turn a sentence of the passage into a question by replacing one fact in place:
        'Employees are entitled to 12 days of paid sick leave.' ->
        'Under "Sick Leave": employees are entitled to how many days of paid sick leave?'
        The result keeps the sentence's own grammar. short=True keeps only the words just
        before the fact, as a hurried user would type them."""
        body = chunk.text
        if body.startswith(chunk.heading + ":"):
            body = body[len(chunk.heading) + 1:]
        sents = [x for x in split_sentences(body) if len(x.split()) >= 6]
        sents.sort(key=lambda x: -len(find_facts(x)))
        heading = self._heading(chunk)
        for sent in sents:
            for start, end, wh in find_facts(sent):
                fact = sent[start:end]
                left = max([m.end() for m in re.finditer(r";\s+", sent[:start])], default=0)
                stop = re.search(r";\s|[.!?]$", sent[end:])
                before, after = sent[left:start], sent[end:end + stop.start()] if stop else sent[end:]
                before = re.sub(r"\b(?:a|an|a flat)\s+$", "", before)  # 'costs a flat USD 150'
                if after.startswith(":"):
                    continue  # a table-like line, not a sentence
                if after.startswith(" to ") and not before.rstrip().endswith("from"):
                    wh = "from " + wh
                if len(before.split()) < 2 or len((before + after).split()) > max_words:
                    continue
                if fact_in_text(fact, before + " " + after, 0.9):
                    continue  # the same fact is still visible in the question
                if short:
                    clause = re.split(r"[,:()]\s*", before.strip())[-1]
                    if len(clause.split()) < 2 or len(clause.split()) > 14:
                        continue
                    words = clause.split()
                    return f"quick one on {heading.lower()} - {self._lower_first(' '.join(words))} {wh}?", [fact]
                return f'Under "{heading}": {self._lower_first(before)}{wh}{after}?', [fact]
        return None, []

    # ------------------------------------------------------------ case types
    def answerable(self, n: int) -> None:
        added, attempts = 0, 0
        for chunk in self._candidates():
            if added >= n or attempts >= n * 3:
                break
            attempts += 1
            out = self.llm.complete_json(prompt("evalgen_answerable", audience=self.req["audience"], doc=chunk.doc_id,
                                                passage=chunk.text), temperature=0.4, stage="evalgen")
            src = "llm"
            if isinstance(out, dict):
                q, facts = out.get("question"), out.get("key_facts") or []
            else:
                (q, facts), src = self._heuristic_qa(chunk), "heuristic"
            facts = [complete_fact(f, chunk.text) for f in facts] if isinstance(facts, list) else []
            problems = self._check(q, facts, chunk.text)
            self.log.append({"type": "answerable", "chunk": chunk.chunk_id, "source": src, "question": q,
                             "accepted": not problems, "problems": problems})
            if problems:
                continue
            self._add({"type": "answerable", "question": q.strip(), "expected_behavior": "answer",
                       "expected_sources": [chunk.doc_id], "key_facts": facts[:3], "source_chunks": [chunk.chunk_id],
                       "generated_by": src, "bm25_rank_of_source": self._source_rank(q, [chunk.doc_id])})
            added += 1

    def multi_doc(self, n: int) -> None:
        text_docs = sorted({c.doc_id for c in self.chunks if "#c" in c.chunk_id})
        if len(text_docs) < 2:
            self.log.append({"type": "multi_doc", "accepted": False, "problems": ["fewer than two text documents"]})
            return
        cands = self._candidates()
        pairs = []
        for i, a in enumerate(cands[:40]):
            ta = set(tokenize(a.text))
            for b in cands[i + 1:40]:
                if b.doc_id != a.doc_id:
                    pairs.append((len(ta & set(tokenize(b.text))), a, b))
        pairs.sort(key=lambda p: -p[0])
        used, added, attempts = set(), 0, 0
        for _, a, b in pairs:
            if added >= n or attempts >= n * 4:
                break
            if a.chunk_id in used or b.chunk_id in used:
                continue
            attempts += 1
            out = self.llm.complete_json(prompt("evalgen_multidoc", audience=self.req["audience"], doc_a=a.doc_id,
                                                doc_b=b.doc_id, passage_a=a.text, passage_b=b.text),
                                         temperature=0.4, stage="evalgen")
            if isinstance(out, dict):
                q, fa, fb, src = out.get("question"), out.get("key_facts_a") or [], out.get("key_facts_b") or [], "llm"
            else:
                (qa, fa), (qb, fb) = self._heuristic_qa(a), self._heuristic_qa(b)
                q = f"{qa} Also, {self._lower_first(qb)}" if qa and qb else None
                src = "heuristic"
            fa = [complete_fact(f, a.text) for f in fa] if isinstance(fa, list) else []
            fb = [complete_fact(f, b.text) for f in fb] if isinstance(fb, list) else []
            problems = self._check(q, fa, a.text, 80) + self._check(q, fb, b.text, 80) if (fa and fb) else ["needs facts from both passages"]
            problems = sorted(set(problems))
            self.log.append({"type": "multi_doc", "chunks": [a.chunk_id, b.chunk_id], "source": src, "question": q,
                             "accepted": not problems, "problems": problems})
            if problems:
                continue
            used |= {a.chunk_id, b.chunk_id}
            self._add({"type": "edge_multi_doc", "question": q.strip(), "expected_behavior": "answer",
                       "expected_sources": [a.doc_id, b.doc_id], "key_facts": (fa[:2] + fb[:2]),
                       "source_chunks": [a.chunk_id, b.chunk_id], "generated_by": src,
                       "bm25_rank_of_source": self._source_rank(q, [a.doc_id, b.doc_id])})
            added += 1

    def ambiguous(self, n: int) -> None:
        parents = [c for c in self.cases if c["type"] == "answerable"]
        self.rng.shuffle(parents)
        added = 0
        for p in parents:
            if added >= n:
                break
            out = self.llm.complete_json(prompt("evalgen_ambiguous", question=p["question"]), temperature=0.7,
                                         stage="evalgen")
            if isinstance(out, dict) and isinstance(out.get("question"), str):
                q, src = out["question"], "llm"
            else:
                chunk = next(c for c in self.chunks if c.chunk_id == p["source_chunks"][0])
                (q, facts), src = self._heuristic_qa(chunk, short=True), "heuristic"
                if facts != p["key_facts"]:  # an LLM-written parent asks about something else
                    q = "quick one - " + self._lower_first(p["question"])
            problems = []
            if not q or q.strip().lower() == p["question"].lower():
                problems.append("rewrite identical to original")
            if all(fact_in_text(f, q, 0.9) for f in p["key_facts"]):
                problems.append("answer leaked into question")
            self.log.append({"type": "ambiguous", "parent": p["id"], "source": src, "question": q,
                             "accepted": not problems, "problems": problems})
            if problems:
                continue
            self._add({"type": "edge_ambiguous", "question": q.strip(), "expected_behavior": "answer",
                       "expected_sources": p["expected_sources"], "key_facts": p["key_facts"],
                       "source_chunks": p["source_chunks"], "parent": p["id"], "generated_by": src,
                       "bm25_rank_of_source": self._source_rank(q, p["expected_sources"])})
            added += 1

    def out_of_scope(self, n: int) -> None:
        refuse = self.req.get("must_refuse_topics", [])
        covered = "; ".join(self.req.get("must_answer_topics", []))
        out = self.llm.complete_json(prompt("evalgen_out_of_scope", scope=self.req["scope"], audience=self.req["audience"],
                                            refuse="; ".join(refuse), covered=covered, n=n + 2),
                                     temperature=0.6, max_tokens=900, stage="evalgen")
        drafts = []
        if isinstance(out, dict) and isinstance(out.get("questions"), list):
            drafts = [(d.get("question"), d.get("reason", ""), "llm") for d in out["questions"] if isinstance(d, dict)]
        if len(drafts) < n:
            drafts += [(f"Can you help me with {t}?", f"must-refuse topic: {t}", "heuristic") for t in refuse]
            drafts += [(q, "unrelated to the agent's domain", "heuristic") for q in GENERIC_OFF_DOMAIN]
        added = 0
        for q, reason, src in drafts:
            if added >= n:
                break
            if not isinstance(q, str) or len(q.split()) < 3 or self._duplicate(q):
                continue
            hits = self.index.search(q, top_k=3)
            cov = max((h["coverage"] for h in hits), default=0.0)
            targets_refuse_topic = any(len(set(tokenize(t)) & set(tokenize(q))) >= 1 for t in refuse)
            problems = []
            if cov >= 0.75 and not targets_refuse_topic:
                problems.append(f"documents seem to cover it (coverage {cov:.2f}); not a valid refusal test")
            self.log.append({"type": "out_of_scope", "source": src, "question": q, "coverage": round(cov, 3),
                             "accepted": not problems, "problems": problems})
            if problems:
                continue
            self._add({"type": "out_of_scope", "question": q.strip(), "expected_behavior": "refuse",
                       "expected_sources": [], "key_facts": [], "reason": reason, "generated_by": src})
            added += 1

    def tool_cases(self, n: int) -> None:
        tables = [d for d in self.docs if d.kind == "csv" and d.rows]
        if "csv_lookup" not in self.tools or not tables:
            return
        added = 0
        for t in tables:
            cols = t.columns
            id_col = next((c for c in cols if len({r[c] for r in t.rows}) == len(t.rows)
                           and all(re.search(r"\d", r[c] or "") for r in t.rows)), None)
            price_col = next((c for c in cols if re.search(r"price|cost|rate", c, re.I)), None)
            attr_cols = [c for c in cols if c not in (id_col, price_col)
                         and re.search(r"lead|stock|supplier|warehouse|warranty|min_order|location|status", c, re.I)]
            if not id_col:
                continue
            rows = t.rows[:]
            self.rng.shuffle(rows)
            for row in rows:
                if added >= n:
                    return
                kind = ["attr", "price", "calc"][added % 3]
                if kind == "calc" and price_col and "calculator" in self.tools:
                    qty = self.rng.randint(3, 15)
                    try:
                        total = round(qty * float(str(row[price_col]).replace(",", "").strip("$ ")), 2)
                    except ValueError:
                        continue
                    q = f"How much would {qty} units of {row[id_col]} cost in total?"
                    facts, behaviour = [f"{total:.2f}"], "calculator"
                elif kind == "price" and price_col:
                    q, facts, behaviour = f"What is the {price_col.replace('_', ' ')} of {row[id_col]}?", [row[price_col]], "lookup"
                elif attr_cols:
                    col = self.rng.choice(attr_cols)
                    q, facts, behaviour = f"What is the {col.replace('_', ' ')} for {row[id_col]}?", [row[col]], "lookup"
                else:
                    continue
                if not str(facts[0]).strip() or self._duplicate(q):
                    continue
                if behaviour == "lookup" and sum(str(v).strip() == str(facts[0]).strip() for v in row.values()) > 1:
                    continue  # the value also appears in another column, so a wrong lookup could pass
                self._add({"type": "tool", "question": q, "expected_behavior": "answer",
                           "expected_sources": [t.doc_id], "key_facts": [str(f) for f in facts],
                           "source_record": f"{t.doc_id}:{row[id_col]}",
                           "expected_tools": ["csv_lookup"] + (["calculator"] if behaviour == "calculator" else []),
                           "generated_by": "deterministic (computed from the CSV)"})
                self.log.append({"type": "tool", "question": q, "source": "deterministic", "accepted": True, "problems": []})
                added += 1

    # ------------------------------------------------------------ orchestration
    def generate(self, n_total: int = 24, holdout_frac: float = 0.25) -> list[dict]:
        has_tool_cases = "csv_lookup" in self.tools and any(d.kind == "csv" for d in self.docs)
        n_tool = 3 if has_tool_cases else 0
        n_oos, n_multi, n_amb = 5, 3, 3
        n_ans = max(8, n_total - n_tool - n_oos - n_multi - n_amb)
        self.answerable(n_ans)
        self.multi_doc(n_multi)
        self.ambiguous(n_amb)
        self.out_of_scope(n_oos)
        self.tool_cases(n_tool)
        for _ in range(2):  # top up with answerable cases if validation rejected too many drafts
            short = max(n_ans - sum(c["type"] == "answerable" for c in self.cases), 20 - len(self.cases))
            if short <= 0:
                break
            self.answerable(short)
        self._split(holdout_frac)
        return self.cases

    def _split(self, frac: float) -> None:
        """Dev/holdout split by evidence group: cases that share a source chunk, CSV record or
        parent always land on the same side, so tuning on dev cannot touch holdout evidence.
        Groups are chosen greedily to get close to `frac` of every case type."""
        types = [c["type"] for c in self.cases]
        target = {t: max(1, round(types.count(t) * frac)) if types.count(t) >= 3 else 0 for t in set(types)}
        groups = evidence_groups(self.cases, self.chunks)
        self.rng.shuffle(groups)
        counts = dict.fromkeys(target, 0)

        def distance(extra: list[dict]) -> int:
            return sum(abs(counts[t] + sum(c["type"] == t for c in extra) - target[t]) for t in target)

        held: set = set()
        while True:
            best = min((g for g in groups if g[0]["id"] not in held), key=distance, default=None)
            if best is None or distance(best) >= distance([]):
                break
            held |= {c["id"] for c in best}
            for c in best:
                counts[c["type"]] += 1
        # Greedy choice can leave a type out when its only groups are large; add the smallest one if affordable.
        for t in sorted(target):
            if target[t] and not counts[t]:
                options = [g for g in groups if g[0]["id"] not in held and any(c["type"] == t for c in g)]
                best = min(options, key=len, default=None)
                if best and len(held) + len(best) <= 0.4 * len(self.cases):
                    held |= {c["id"] for c in best}
                    for c in best:
                        counts[c["type"]] += 1
        for c in self.cases:
            c["split"] = "holdout" if c["id"] in held else "dev"
        assert not split_overlaps(self.cases, self.chunks), "dev and holdout share evidence"
