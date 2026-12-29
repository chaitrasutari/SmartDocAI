"""Answering and summarizing over retrieved chunks."""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import List, Protocol

from ..index import Hit

log = logging.getLogger(__name__)
DEFAULT_QA_MODEL = "deepset/bert-base-cased-squad2"
WORD = re.compile(r"[a-z0-9']+")
STOPWORDS = {"the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "and",
             "or", "for", "on", "at", "by", "with", "what", "which", "who", "how",
             "does", "do", "did", "this", "that", "it", "be", "as", "from"}


@dataclass
class Answer:
    answer: str
    score: float
    page: int
    chunk_id: str
    context: str
    backend: str


class Reader(Protocol):
    name: str

    def answer(self, question: str, hits: List[Hit]) -> Answer | None: ...


class SpanReader:
    """Extractive BERT fine-tuned on SQuAD 2.0, which can abstain.

    The model is called directly rather than through a pipeline, because
    transformers v5 removed the question-answering pipeline. Doing it by hand
    also makes the abstention explicit: SQuAD 2.0 models score "no answer" at
    the [CLS] token, and a span only wins if it beats that.
    """

    def __init__(self, model_name: str = DEFAULT_QA_MODEL, max_answer_tokens: int = 40,
                 null_margin: float = 0.0):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.name = f"span:{model_name}"
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self._model.eval()
        self.max_answer_tokens = max_answer_tokens
        # Raise this to make the model abstain more readily.
        self.null_margin = null_margin

    def _best_span(self, question: str, context: str):
        """Return (text, score) for the best span, or None to abstain."""
        torch = self._torch
        encoded = self._tokenizer(question, context, return_tensors="pt",
                                  truncation="only_second", max_length=384,
                                  return_offsets_mapping=True)
        offsets = encoded.pop("offset_mapping")[0]
        sequence_ids = encoded.sequence_ids(0)
        with torch.no_grad():
            output = self._model(**encoded)
        start_logits = output.start_logits[0]
        end_logits = output.end_logits[0]

        # Only tokens belonging to the context can be answers.
        context_positions = [i for i, s in enumerate(sequence_ids) if s == 1]
        if not context_positions:
            return None
        null_score = float(start_logits[0] + end_logits[0])

        best, best_score = None, float("-inf")
        for start in context_positions:
            for end in range(start, min(start + self.max_answer_tokens,
                                        context_positions[-1] + 1)):
                score = float(start_logits[start] + end_logits[end])
                if score > best_score:
                    best, best_score = (start, end), score
        if best is None or best_score <= null_score + self.null_margin:
            return None  # the model prefers "no answer here"

        start_char = int(offsets[best[0]][0])
        end_char = int(offsets[best[1]][1])
        text = context[start_char:end_char].strip()
        if not text:
            return None
        # A readable confidence: how much the span beats the null option.
        probability = 1 / (1 + pow(2.718281828, -(best_score - null_score)))
        return text, probability

    def answer(self, question: str, hits: List[Hit]) -> Answer | None:
        best = None
        for hit in hits:
            found = self._best_span(question, hit.text)
            if found is None:
                continue
            text, score = found
            if best is None or score > best.score:
                best = Answer(text, round(float(score), 4), hit.page, hit.chunk_id,
                              hit.text, self.name)
        return best


class SentenceReader:
    """Picks the sentence sharing the most words with the question.

    No model download, so tests and offline machines work. It cannot abstain
    the way a SQuAD 2.0 model can.
    """

    name = "sentence-overlap"

    def answer(self, question: str, hits: List[Hit]) -> Answer | None:
        wanted = {w for w in WORD.findall(question.lower()) if w not in STOPWORDS}
        if not wanted:
            return None
        best, best_score, best_hit = None, 0.0, None
        for hit in hits:
            for sentence in re.split(r"(?<=[.!?])\s+", hit.text):
                words = set(WORD.findall(sentence.lower()))
                if not words:
                    continue
                score = len(wanted & words) / len(wanted)
                if score > best_score:
                    best, best_score, best_hit = sentence.strip(), score, hit
        if best is None or best_score == 0:
            return None
        return Answer(best, round(best_score, 4), best_hit.page, best_hit.chunk_id,
                      best_hit.text, self.name)


def build_reader(backend: str | None = None, model_name: str | None = None) -> Reader:
    backend = (backend or os.getenv("SMARTDOC_READER", "auto")).lower()
    model_name = model_name or os.getenv("SMARTDOC_QA_MODEL", DEFAULT_QA_MODEL)
    if backend == "sentence":
        return SentenceReader()
    if backend == "span":
        return SpanReader(model_name)
    if backend != "auto":
        raise ValueError(f"Unknown reader {backend!r}.")
    try:
        return SpanReader(model_name)
    except Exception as exc:
        log.warning("Falling back to the sentence reader: %s", exc)
        return SentenceReader()


def summarize(text: str, max_sentences: int = 5) -> str:
    """Extractive summary: the sentences with the most frequent content words.

    Sentences are returned in their original order, so the summary still reads
    in sequence.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))
                 if s.strip()]
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    counts: dict[str, int] = {}
    for sentence in sentences:
        for word in WORD.findall(sentence.lower()):
            if word not in STOPWORDS:
                counts[word] = counts.get(word, 0) + 1

    def weight(sentence: str) -> float:
        words = [w for w in WORD.findall(sentence.lower()) if w not in STOPWORDS]
        return sum(counts.get(w, 0) for w in words) / len(words) if words else 0.0

    ranked = sorted(range(len(sentences)), key=lambda i: -weight(sentences[i]))
    return " ".join(sentences[i] for i in sorted(ranked[:max_sentences]))
