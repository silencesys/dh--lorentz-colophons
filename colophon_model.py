"""Find the colophons on manuscript pages with a model trained by colophons_pipeline.ipynb, using only NumPy and
Pillow: no scikit-learn, PyTorch or SciPy, and no pickles, so it doesn't depend on the versions the model was trained
with. The model is one file, colophon_model.npz, written by the notebook's "The model in one file" cell.

    from colophon_model import ColophonModel

    model = ColophonModel("colophon_model.npz")
    result = model("page.xml")    # ALTO or PAGE XML with its lines and their text (Kraken, eScriptorium), by the image
    result = model({"image_path": "page.jpg", "lines": lines})  # lines as the task gives them
    result = model("page.jpg")    # an image: needs Kraken (pip install kraken) to find and read its lines

    # an image read with other Kraken models than those the model was trained with: a file's path or its address
    model = ColophonModel("colophon_model.npz", reading_model="reading.mlmodel", segmentation_model="lines.mlmodel")

Needs Python 3.10 or later, NumPy and Pillow; Kraken only for images. The clues and boxes are computed by the
notebook's own functions, copied below as they are; the trained models are evaluated with NumPy.
"""

import collections
import difflib
import importlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import unicodedata
import urllib.parse
import urllib.request
import uuid
import warnings
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

FORMAT = 2  # the version of the model file's layout that this module reads
STATE_NAMES = ['BASE', 'CANDIDATES', 'COMBINING_AS_LETTERS', 'CONTEXT', 'CUT_MODEL', 'CUT_THRESHOLD', 'DECODER', 'DICTIONARY', 'DIRECTIONS', 'EDGE_CLUES', 'EDGE_MODELS', 'EDGE_SOURCES', 'END_OF_TEXT', 'END_OF_TEXT_WORDS', 'FIRST', 'FOLLOWING', 'FORMULAS', 'INK', 'INSIDE', 'KEYWORD_REGEXES', 'KRAKEN_CLUES', 'KRAKEN_DEVICE', 'KRAKEN_MODEL', 'KRAKEN_SEGMENTATION_MODEL', 'LAYOUT', 'LEXICON', 'LINE_MODEL', 'MAX_SPAN', 'NUMERAL', 'OFFSETS', 'OUT', 'PAD', 'PAGE_MODEL', 'PAGE_SIGNALS', 'PAGE_THRESHOLD', 'PRECEDING', 'PROFILE_BINS', 'SCRIPT_CLUES', 'SCRIPT_MEASURES', 'SECOND', 'SEEDS', 'SPAN', 'SPAN_TEXT', 'SPECIAL_LETTERS', 'STYLE', 'SUMMARY', 'TEXT', 'TRAINING_SEEDS', 'VISUAL_ONLY', 'VOCABULARY', 'WORDS', 'settings']
# Settings a model file exported before they existed lacks: their values then.
OPTIONAL_STATE = {"KRAKEN_SEGMENTATION_MODEL": ""}

# The workshop toolkit's helpers that the functions use, copied.

def pixels(box: list, width: int, height: int) -> tuple | None:
    """The pixels a box covers on a page of `width` by `height` pixels, as inclusive bounds `(x0, y0, x1, y1)`; None
    when it covers none of the page."""
    x, y, w, h = box
    x0, y0 = max(_round(x), 0), max(_round(y), 0)
    x1, y1 = min(_round(x + w), width - 1), min(_round(y + h), height - 1)
    if x0 > x1 or y0 > y1:
        return None
    return x0, y0, x1, y1


def iou(a: list, b: list, width: int, height: int) -> float:
    """The intersection over union of two boxes on a page of `width` by `height` pixels; 0 when both are empty."""
    bounds_a, bounds_b = pixels(a, width, height), pixels(b, width, height)
    shared = None
    if bounds_a is not None and bounds_b is not None:
        x0, y0 = max(bounds_a[0], bounds_b[0]), max(bounds_a[1], bounds_b[1])
        x1, y1 = min(bounds_a[2], bounds_b[2]), min(bounds_a[3], bounds_b[3])
        if x0 <= x1 and y0 <= y1:
            shared = (x0, y0, x1, y1)
    intersection = _area(shared)
    union = _area(bounds_a) + _area(bounds_b) - intersection
    return intersection / union if union else 0.0


def in_box(point: list, box: list) -> bool:
    """Whether the point lies inside the box `[x, y, w, h]` or on its edges."""
    px, py = point
    x, y, w, h = box
    return x <= px <= x + w and y <= py <= y + h


def _round(value: float) -> int:
    """Rounded half up, negative values too."""
    return math.floor(value + 0.5)


def _area(bounds: tuple | None) -> int:
    if bounds is None:
        return 0
    return (bounds[2] - bounds[0] + 1) * (bounds[3] - bounds[1] + 1)


ABBREVIATIONS = str.maketrans({'ſ': 's', 'ꝑ': 'p', 'ꝓ': 'p', 'ꝗ': 'q', 'ꝙ': 'q', 'ꝛ': 'r', 'ꝰ': 'us', 'ꝯ': 'con', '⁊': 'et'})

def fold(text: str) -> str:
    """The text in lower case, with the transcription's abbreviation marks as plain letters (`ſ` s, `ꝑ` p, `⁊` et,
    ...) and combining marks dropped."""
    decomposed = unicodedata.normalize("NFD", text.lower().translate(ABBREVIATIONS))
    return "".join(character for character in decomposed if not unicodedata.combining(character))


def words(text: str) -> str:
    """The folded text's words, separated by single spaces."""
    return " ".join(re.findall(r"\w+", fold(text)))


def has_word(text: str, phrases: list) -> bool:
    """Whether the text, folded, holds one of `phrases` as whole words."""
    padded = f" {words(text)} "
    return any(f" {phrase} " in padded for phrase in phrases)


COLOPHON_WORDS = ('explicit', 'expliciunt', 'finit', 'finis', 'finitus', 'anno domini', 'amen', 'deo gracias', 'scripsit', 'scriptus', 'per manus')

def has_colophon_word(text: str) -> bool:
    """Whether the text, folded (see `text.fold`), holds one of `COLOPHON_WORDS` as whole words."""
    return has_word(text, COLOPHON_WORDS)


geometry = SimpleNamespace(iou=iou, in_box=in_box)
text = SimpleNamespace(fold=fold, words=words)
colophons = SimpleNamespace(has_colophon_word=has_colophon_word, COLOPHON_WORDS=COLOPHON_WORDS)

KRAKEN, _base_cache, _ink_cache, _neighbour_cache, _text_rows = {}, {}, {}, {}, {}
_text_summary = np.zeros((0, 32))


def _ndimage():
    """SciPy's ndimage when it's there; else a small stand-in with the one function used, `label`."""
    try:
        from scipy import ndimage

        return ndimage
    except ImportError:
        return SimpleNamespace(label=_label)


def _label(mask):
    """Connected regions of a boolean image (4-connected, as SciPy's default): the labels and their number."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    count = 0
    height, width = mask.shape
    for y, x in zip(*np.nonzero(mask), strict=True):
        if labels[y, x]:
            continue
        count += 1
        stack = [(y, x)]
        labels[y, x] = count
        while stack:
            cy, cx = stack.pop()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = count
                    stack.append((ny, nx))
    return labels, count


# The trained models, evaluated with NumPy.


class Trees:
    """A gradient-boosted tree model (scikit-learn's HistGradientBoosting), from its trees' nodes: `predict_proba`
    for a classifier, `predict` for a regressor, as scikit-learn computes them."""

    def __init__(self, spec, arrays):
        self.kind = spec["kind"]
        self.classes_ = np.asarray(spec["classes"]) if spec.get("classes") is not None else None
        self.baseline = np.asarray(arrays[spec["baseline"]], dtype=float).ravel()
        self.k = int(spec["per_iteration"])
        self.offsets = arrays[spec["offsets"]]
        self.feature = arrays[spec["feature"]]
        self.threshold = arrays[spec["threshold"]]
        self.missing_left = arrays[spec["missing_left"]].astype(bool)
        self.left = arrays[spec["left"]]
        self.right = arrays[spec["right"]]
        self.leaf = arrays[spec["leaf"]].astype(bool)
        self.value = arrays[spec["value"]]

    def raw(self, X):
        X = np.asarray(X, dtype=float)
        out = np.tile(self.baseline, (len(X), 1))
        rows = np.arange(len(X))
        for t in range(len(self.offsets) - 1):
            start = self.offsets[t]
            node = np.zeros(len(X), dtype=np.int64)
            while True:
                at = start + node
                inner = ~self.leaf[at]
                if not inner.any():
                    break
                r, a = rows[inner], at[inner]
                x = X[r, self.feature[a]]
                go_left = np.where(np.isnan(x), self.missing_left[a], x <= self.threshold[a])
                node[r] = np.where(go_left, self.left[a], self.right[a])
            out[:, t % self.k] += self.value[start + node]
        return out

    def predict_proba(self, X):
        raw = self.raw(X)
        if self.k == 1:
            positive = 1.0 / (1.0 + np.exp(-raw[:, 0]))
            return np.column_stack([1.0 - positive, positive])
        raw = raw - raw.max(axis=1, keepdims=True)
        e = np.exp(raw)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        if self.kind == "regressor":
            return self.raw(X)[:, 0]
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class Tfidf:
    """scikit-learn's TfidfVectorizer at prediction time: letter sequences within words (`char_wb`) or word
    sequences, counted, sublinear, weighted by their inverse document frequency and normalized; each row as the
    indices and values of its non-zero columns."""

    def __init__(self, spec, arrays):
        self.analyzer = spec["analyzer"]
        self.low, self.high = spec["ngram_range"]
        self.lowercase = spec["lowercase"]
        self.sublinear = spec["sublinear_tf"]
        self.norm = spec["norm"]
        self.token = re.compile(spec["token_pattern"]) if spec["token_pattern"] else None
        self.index = {term: k for k, term in enumerate(spec["terms"])}
        self.idf = arrays[spec["idf"]].astype(float) if spec.get("idf") else None
        self.width = len(spec["terms"])

    def grams(self, document):
        if self.lowercase:
            document = document.lower()
        if self.analyzer == "char_wb":
            out = []
            for word in re.sub(r"\s\s+", " ", document).split():
                word = f" {word} "
                for n in range(self.low, self.high + 1):
                    offset = 0
                    out.append(word[offset : offset + n])
                    while offset + n < len(word):
                        offset += 1
                        out.append(word[offset : offset + n])
                    if offset == 0:  # a word shorter than n
                        break
            return out
        tokens = self.token.findall(document)
        out = []
        for n in range(self.low, self.high + 1):
            out += [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
        return out

    def row(self, document):
        counts = collections.Counter(self.index[g] for g in self.grams(document) if g in self.index)
        if not counts:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        indices = np.fromiter(counts, dtype=np.int64)
        values = np.array([counts[i] for i in indices], dtype=np.float64)
        if self.sublinear:
            values = 1.0 + np.log(values)
        if self.idf is not None:
            values = values * self.idf[indices]
        if self.norm == "l2":
            values = values / max(np.sqrt((values**2).sum()), 1e-300)
        return indices, values


class Logistic:
    """A two-class logistic regression: the chance of the second class."""

    def __init__(self, spec, arrays):
        self.coef = arrays[spec["coef"]].ravel().astype(float)
        self.intercept = float(spec["intercept"])

    def chance(self, rows):
        z = np.array([self.coef[i] @ v + self.intercept if len(i) else self.intercept for i, v in rows])
        return 1.0 / (1.0 + np.exp(-z))


class TextTools:
    """Each line's text rows as the notebook builds them: its own letter, word and raw-mark sequences side by side,
    and with them the letter sequences of the lines before and after (`build_text_matrices`); and its text summary."""

    def __init__(self, spec, arrays):
        self.letters, self.words, self.marks = (Tfidf(spec[k], arrays) for k in ("letters", "words", "marks"))
        # the summary's directions, one row each (kept as float16 in the file, to keep it small)
        self.components = arrays[spec["components"]].astype(np.float32)
        self.summary_width = int(spec["summary_width"])

    def page(self, page):
        own = [normalized_words(line["text"]) for line in page["lines"]]
        raw = [unicodedata.normalize("NFD", line["text"].lower()) for line in page["lines"]]
        before, after = neighbours_text(page, -1), neighbours_text(page, 1)
        shift_words = self.letters.width
        shift_marks = shift_words + self.words.width
        own_rows, context_rows, summary = [], [], np.zeros((len(own), self.summary_width))
        for k in range(len(own)):
            parts = [self.letters.row(own[k]), self.words.row(own[k]), self.marks.row(raw[k])]
            i = np.concatenate([parts[0][0], parts[1][0] + shift_words, parts[2][0] + shift_marks])
            v = np.concatenate([p[1] for p in parts])
            own_rows.append((i, v))
            shift = shift_marks + self.marks.width
            b, a = self.letters.row(before[k]), self.letters.row(after[k])
            context_rows.append(
                (np.concatenate([i, b[0] + shift, a[0] + shift + self.letters.width]), np.concatenate([v, b[1], a[1]]))
            )
            if len(i):
                summary[k, : self.components.shape[0]] = self.components[:, i] @ v
        return own_rows, context_rows, summary


class SequenceTagger:
    """The sequence model (`make_tagger`) in NumPy: a layer per line, a convolution over 5 neighbouring lines, a
    two-layer bidirectional GRU over the page, and the three logits, as PyTorch computes them (in eval mode)."""

    def __init__(self, spec, arrays):
        self.w = {name: arrays[key].astype(np.float64) for name, key in spec["weights"].items()}
        self.layers = int(spec.get("layers", 2))

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def gru(self, x, suffix):
        w_ih, w_hh = self.w[f"page.weight_ih_{suffix}"], self.w[f"page.weight_hh_{suffix}"]
        b_ih, b_hh = self.w[f"page.bias_ih_{suffix}"], self.w[f"page.bias_hh_{suffix}"]
        hidden = w_hh.shape[1]
        h, out = np.zeros(hidden), np.zeros((len(x), hidden))
        gates_x = x @ w_ih.T + b_ih
        for t in range(len(x)):
            gx, gh = gates_x[t], w_hh @ h + b_hh
            r = self.sigmoid(gx[:hidden] + gh[:hidden])
            z = self.sigmoid(gx[hidden : 2 * hidden] + gh[hidden : 2 * hidden])
            n = np.tanh(gx[2 * hidden :] + r * gh[2 * hidden :])
            h = (1 - z) * n + z * h
            out[t] = h
        return out

    def logits(self, x):
        h = np.maximum(x @ self.w["vector.0.weight"].T + self.w["vector.0.bias"], 0)
        conv_w, conv_b = self.w["neighbours.weight"], self.w["neighbours.bias"]
        padded = np.vstack([np.zeros((2, h.shape[1])), h, np.zeros((2, h.shape[1]))])
        conv = np.stack([sum(conv_w[:, :, k] @ padded[t + k] for k in range(5)) + conv_b for t in range(len(h))])
        h = h + np.maximum(conv, 0)
        for layer in range(self.layers):
            forward = self.gru(h, f"l{layer}")
            backward = self.gru(h[::-1], f"l{layer}_reverse")[::-1]
            h = np.hstack([forward, backward])
        return h @ self.w["tags.weight"].T + self.w["tags.bias"]


class SpanText:
    """The span text model: TF-IDF of a span's letter sequences, and a logistic regression; `chance` as in the
    notebook."""

    def __init__(self, spec, arrays):
        self.vectorizer = Tfidf(spec["vectorizer"], arrays)
        self.regression = Logistic(spec, arrays)

    def chance(self, texts):
        return self.regression.chance([self.vectorizer.row(t) for t in texts])


def tagger_probabilities(tagger, X, scaled=False):
    """The sequence model's probabilities of OUT, FIRST and INSIDE for one page's line vectors."""
    model, scaler = tagger
    if not len(X):
        return np.zeros((0, 3))
    logits = model.logits(X if scaled else scaler(X).astype(np.float64))
    logits = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


# The notebook's own functions, copied as they are.

class Scaler:
    """Puts clues on one scale (median 0, interquartile range 1, clipped at ±5), missing ones at 0, and says where
    they were missing (for the clues that can be)."""

    def __init__(self, X):
        with warnings.catch_warnings():  # a clue missing on every line gets 0 and 1
            warnings.simplefilter("ignore", RuntimeWarning)
            self.median = np.nan_to_num(np.nanmedian(X, axis=0))
            spread = np.nanpercentile(X, 75, axis=0) - np.nanpercentile(X, 25, axis=0)
            spread = np.where(np.isnan(spread) | (spread <= 0), np.nan_to_num(np.nanstd(X, axis=0)), spread)
        self.spread = np.where(spread > 0, spread, 1.0)
        self.missing = np.flatnonzero(np.isnan(X).any(axis=0))

    def __call__(self, X):
        z = np.clip(np.nan_to_num((X - self.median) / self.spread), -5, 5)
        return np.hstack([z, np.isnan(X[:, self.missing])]).astype(np.float32)


def _max(values, empty=0.0):
    values = values[~np.isnan(values)]
    return float(values.max()) if len(values) else empty


def abbreviation_density(line_text):
    """The share of the line's characters that are abbreviation marks or superscript letters."""
    characters = [c for c in unicodedata.normalize("NFD", line_text.lower()) if not c.isspace()]
    marks = sum(c in SPECIAL_LETTERS or c in COMBINING_AS_LETTERS or unicodedata.combining(c) for c in characters)
    return marks / max(len(characters), 1)


def around(own, names, above, below):
    """`AROUND`: the strongest values over the three lines below each line, and over the three above it."""

    def chain(step):
        first = step
        second = np.where(first >= 0, step[np.maximum(first, 0)], -1)
        third = np.where(second >= 0, step[np.maximum(second, 0)], -1)
        return first, second, third

    def strongest(values, steps):
        stacked = np.column_stack([taken(values, s) for s in steps])
        known = np.isfinite(stacked).any(axis=1)
        out = np.full(len(values), np.nan)
        out[known] = np.nanmax(stacked[known], axis=1)
        return out

    downs, ups = chain(below), chain(above)
    columns = [strongest(own[:, names.index(name)], downs) for name in FOLLOWING]
    columns += [strongest(own[:, names.index(name)], ups) for name in PRECEDING]
    return np.column_stack(columns)


def base_features(page):
    if page["id"] not in _base_cache:
        boxes = line_boxes(page)
        columns = column_numbers(boxes)
        rows = np.arange(*_text_rows[page["id"]])
        parts = [
            layout_features(page, boxes, columns),
            word_features(page),
            ink_features(page, boxes),
            _text_summary[rows],
        ]
        if KRAKEN_CLUES:
            parts.append(kraken_features(page))
        if SCRIPT_CLUES:
            parts.append(script_features(page))
        _base_cache[page["id"]] = np.hstack(parts)
    return _base_cache[page["id"]]


def box_of(page, run, boxes, columns, usual=None):
    """The padded box around the run's lines in its column with the most of them."""
    usual = usual or max(float(np.median(boxes[:, 3] - boxes[:, 1])), 1.0)
    top, bottom, left, right = PAD * usual
    part = max(sorted(set(columns[run])), key=lambda column: sum(columns[i] == column for i in run))
    lines = boxes[[i for i in run if columns[i] == part]]
    x0 = max(lines[:, 0].min() - left, 0)
    y0 = max(lines[:, 1].min() - top, 0)
    x1 = min(lines[:, 2].max() + right, page["width"])
    y1 = min(lines[:, 3].max() + bottom, page["height"])
    box = [x0, y0, max(x1 - x0, 1), max(y1 - y0, 1)]
    return {"box": [round(float(value), 1) for value in box]}


def box_with_cut(page, run, x, boxes, columns):
    if x is not None:
        boxes = boxes.copy()
        boxes[run[0], 0] = min(max(boxes[run[0], 0], x), boxes[run[0], 2] - 1)
    return box_of(page, run, boxes, columns)


def boxes_of_runs(page, runs):
    """A box for each run of lines; with no lines, the page's bottom quarter, as the sample submission gives it."""
    if not page["lines"] or not runs:
        return [{"box": [0, page["height"] * 3 / 4, page["width"], page["height"] / 4]}]
    boxes = line_boxes(page)
    columns = column_numbers(boxes)
    return [box_of(page, run, boxes, columns) for run in runs]


def candidate_boxes(page, p, span_model, scores=None):
    """The page's best candidate spans: first and last line, box, and the span model's score (its expected IoU)."""
    if not page["lines"]:
        return []
    spans, X = spans_of(page, p, getattr(span_model, "span_text", None))
    if not spans:
        return []
    if scores is None:
        scores = span_model.predict(np.where(np.isnan(X).all(axis=0), 0.0, X)) if span_model is not None else None
    if scores is None:
        return []
    boxes, columns = line_boxes(page), column_numbers(line_boxes(page))
    order = np.argsort(-np.asarray(scores))[:CANDIDATES]
    return [
        {
            "first": int(spans[k][0]),
            "last": int(spans[k][1]),
            "box": box_of(page, list(range(spans[k][0], spans[k][1] + 1)), boxes, columns)["box"],
            "score": round(float(scores[k]), 4),
        }
        for k in order
    ]


def capitals_share(line_text):
    letters = [c for c in unicodedata.normalize("NFD", line_text) if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else np.nan


@cache
def catmus_character(character):
    """A character of the NFD text as letters: a special letter or superscript letter as the letters it stands for,
    another combining mark (a tilde, an accent) as nothing."""
    if character in SPECIAL_LETTERS:
        return SPECIAL_LETTERS[character]
    if character in COMBINING_AS_LETTERS:
        return COMBINING_AS_LETTERS[character]
    if unicodedata.combining(character):
        name = unicodedata.name(character, "")
        prefix = "COMBINING LATIN SMALL LETTER "
        if name.startswith(prefix):  # a superscript letter, e.g. "COMBINING LATIN SMALL LETTER T": t
            letters = [word for word in name[len(prefix) :].split() if len(word) == 1]
            return letters[-1].lower() if letters else ""
        return ""
    return character


def catmus_fold(line_text):
    """The line's text in lower case, its abbreviation marks and superscript letters read as letters (ꝑ per, ꝓ pro,
    ꝰ us, ͭ t, ᷑ ur, ...), its other combining marks dropped."""
    return "".join(catmus_character(c) for c in unicodedata.normalize("NFD", line_text.lower()))


def catmus_tokens(line_text):
    """A line's CATMuS-folded words, with u for v and i for j, as the edited texts spell them."""
    return catmus_words(line_text).replace("v", "u").replace("j", "i").split()


def catmus_words(line_text):
    """The CATMuS-folded text's words, separated by single spaces."""
    return " ".join(re.findall(r"\w+", catmus_fold(line_text)))


def choose_spans(spans, scores, second, max_boxes=3):
    """The best span, then the next best that don't overlap it, while their scores reach `second`."""
    chosen = []
    for k in np.argsort(-scores):
        if chosen and (scores[k] < second or len(chosen) >= max_boxes):
            break
        i, j = spans[k]
        if all(j < a or i > b for a, b in chosen):
            chosen.append((i, j))
    return [list(range(i, j + 1)) for i, j in chosen]


def chosen_runs(page, p, ranker=None, decoder=None, edges=None):
    """The runs of lines the page's boxes go around, with the decoding chosen (`DECODER`), or `decoder`; for
    "edges", the edge models `edges` (by default `EDGE_MODELS`, learned on train)."""
    if not page["lines"]:
        return []
    decoder = decoder or DECODER
    if decoder in ("spans", "edges"):
        spans, X = spans_of(page, p, getattr(ranker, "span_text", None))
        runs = choose_spans(spans, ranker.predict(X), SECOND)
        return edge_runs(page, p, runs, edges or EDGE_MODELS) if decoder == "edges" else runs
    return runs_of(p, settings["threshold"], settings["max_boxes"])


@cache
def closeness(token, lexicon=None):
    """The token's best similarity (0 to 1) to a word of the lexicon."""
    lexicon = tuple(LEXICON) if lexicon is None else lexicon
    best = 0.0
    for word in lexicon:
        if abs(len(word) - len(token)) > 3:
            continue
        matcher = difflib.SequenceMatcher(None, token, word)
        if matcher.real_quick_ratio() > best and matcher.quick_ratio() > best:
            best = max(best, matcher.ratio())
    return best


def coloured_share(profile, share_from, share_to):
    """The share of the ink between two places along the line (0 to 1) that's coloured."""
    a, b = int(round(share_from * PROFILE_BINS)), int(round(share_to * PROFILE_BINS))
    ink, coloured = profile[0, a:b].sum(), profile[1, a:b].sum()
    return coloured / ink if ink > 0 else np.nan


def column_numbers(boxes):
    """Each line's column: a new one starts where a line begins two line heights above the one before."""
    if not len(boxes):
        return np.zeros(0, dtype=int)
    usual = np.median(boxes[:, 3] - boxes[:, 1])
    columns = [0]
    for before, box in zip(boxes[:-1], boxes[1:], strict=True):
        columns.append(columns[-1] + int(box[1] < before[1] - 2 * usual))
    return np.array(columns)


def combined(raw):
    """A page's lines' probabilities of OUT, FIRST and INSIDE from `LINE_MODEL`, then their text scores."""
    boosting, sequence = raw[:, :3], raw[:, 3:6]
    mix = {"boosting": boosting, "sequence": sequence, "both": (boosting + sequence) / 2}[LINE_MODEL or "boosting"]
    return np.column_stack([mix, raw[:, 6:]])


def cut_boxes(page, p, runs, model="chosen", threshold=None):
    """The boxes around the runs; with a cut model (by default `CUT_MODEL`), each box's first line starts at the word
    the model picks when it's sure enough of it."""
    model = CUT_MODEL if model == "chosen" else model
    threshold = CUT_THRESHOLD if threshold is None else threshold
    if model is None or not page["lines"] or not runs:
        return boxes_of_runs(page, runs)
    boxes, columns = line_boxes(page), column_numbers(line_boxes(page))
    regions = []
    for run in runs:
        places, X = cut_candidates(page, p, run, boxes)
        x = None
        if len(places) > 1:
            chances = model.predict_proba(X)[:, 1]
            best = 1 + int(np.argmax(chances[1:]))
            if chances[best] >= threshold:
                x = places[best]
        regions.append(box_with_cut(page, run, x, boxes, columns))
    return regions


def cut_candidates(page, p, run, boxes):
    """The places the box's first line may start at (None: the whole line) and each one's clues."""
    k = run[0]
    box = boxes[k]
    width = max(box[2] - box[0], 1.0)
    words = word_starts(page, k, box)
    p_in = p[:, FIRST] + p[:, INSIDE]
    profile = ink_profile(page)[k]
    keyword = [float(any(regex.search(catmus_fold(w)) for regex in KEYWORD_REGEXES)) for w, _, _ in words]
    line = [
        len(run),
        p_in[k],
        p_in[k - 1] if k else 0.0,
        p_in[k + 1] if k + 1 < len(p_in) else 0.0,
        p[k, 3],
        p[k, 4],
        len(words),
        sum(keyword),
    ]
    places, rows = (
        [None],
        [
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                coloured_share(profile, 0, 1),
                np.nan,
                0.0,
                np.nan,
                mean_of([s for _, _, s in words]) if words else np.nan,
                np.nan,
                *line,
            ]
        ],
    )
    for w in range(1, len(words)):
        word, x, sure = words[w]
        share = min(max((x - box[0]) / width, 0.0), 1.0)
        right, left = coloured_share(profile, share, 1), coloured_share(profile, 0, share)
        before = [s for _, _, s in words[:w]]
        places.append(x)
        rows.append(
            [
                1.0,
                share,
                w,
                keyword[w],
                keyword[w + 1] if w + 1 < len(words) else 0.0,
                sum(keyword[w:]),
                float(bool(re.search(r"[.:·/¶;]$", words[w - 1][0]))),
                float(word[:1].isupper() or "¶" in word),
                right,
                left,
                (right if right == right else 0.0) - (left if left == left else 0.0),
                profile[0, int(share * PROFILE_BINS) :].sum() / max(profile[0].sum(), 1.0),
                mean_of([s for _, _, s in words[w:]]),
                mean_of(before) if before else np.nan,
                *line,
            ]
        )
    return places, np.array(rows, dtype=float)


def edge_candidates(n, s, side):
    """The lines that could be the colophon's first (`side="start"`, at or above the anchor `s`) or last line, each
    with the line just outside it (None past the page's edge)."""
    if side == "start":
        return [(k, k - 1 if k > 0 else None) for k in range(max(0, s - MAX_SPAN + 1), s + 1)]
    return [(k, k + 1 if k + 1 < n else None) for k in range(s, min(n, s + MAX_SPAN))]


def edge_rows(page, p, s, side):
    """The clues of each candidate first (or last) line, against the line just outside it."""
    base = base_features(page)
    n = len(p)
    p_in = p[:, FIRST] + p[:, INSIDE]
    t, c = p[:, 3], p[:, 4]
    letters, ends = line_flags(page)
    columns = column_numbers(line_boxes(page))

    def at(values, k, missing=np.nan):
        return values[k] if k is not None else missing

    rows = []
    for k, other in edge_candidates(n, s, side):
        inside = p_in[k : s + 1] if side == "start" else p_in[s : k + 1]
        row = [
            abs(s - k),
            p_in[k],
            at(p_in, other, 0.0),
            p_in[k] - at(p_in, other, 0.0),
            p[k, FIRST],
            at(p[:, FIRST], other, 0.0),
            inside.min(),
            inside.mean(),
            p_in[s],
            t[k],
            at(t, other, 0.0),
            t[k] - at(t, other, 0.0),
            c[k],
            at(c, other, 0.0),
            c[k] - at(c, other, 0.0),
            letters[k],
            at(letters, other, -1.0),
            ends[k],
            at(ends, other, 0.0),
            float(other is None),
            float(other is not None and columns[other] != columns[k]),
        ]
        for name in EDGE_CLUES:
            values = base[:, BASE.index(name)]
            row += [values[k], at(values, other), values[k] - at(values, other), values[s]]
        rows.append(row)
    return np.array(rows, dtype=float)


def edge_runs(page, p, runs, models):
    """Each run of lines redrawn by the edge models, around its likeliest line."""
    if models is None or not runs:
        return runs
    p_in = p[:, FIRST] + p[:, INSIDE]
    redrawn = []
    for run in runs:
        s = run[int(np.argmax(p_in[run]))]
        edges = []
        for side in ("start", "end"):
            chances = models[side].predict_proba(edge_rows(page, p, s, side))[:, 1]
            edges.append(edge_candidates(len(p), s, side)[int(np.argmax(chances))][0])
        redrawn.append(list(range(edges[0], edges[1] + 1)))
    return redrawn


def ensure_kraken():
    """Installs Kraken in Colab. Elsewhere it says how: on a Mac, pip's Kraken brings its own PyTorch, which crashes
    beside conda's (see environment.yml)."""
    if importlib.util.find_spec("kraken") is not None:
        return
    if importlib.util.find_spec("google.colab") is None:
        raise RuntimeError(
            "Kraken isn't installed. In the conda environment: conda install -c conda-forge 'pytorch=2.14' "
            "torchvision, then pip install kraken, then pip uninstall -y torch torchvision (see environment.yml)."
        )
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kraken"], check=True)


@cache
def formula_likeness(line_text):
    """How like a short colophon formula the whole line is (0 to 1); 0 for a line longer than 40 letters."""
    words = " ".join(catmus_tokens(line_text))
    if not words or len(words) > 40:
        return 0.0
    return max(difflib.SequenceMatcher(None, words, formula).ratio() for formula in FORMULAS)


def ink_features(page, boxes):
    if page["id"] not in _ink_cache:
        _ink_cache[page["id"]] = measure_ink(page, boxes)
    return _ink_cache[page["id"]][0][:, : len(INK) + len(STYLE)]


def ink_profile(page):
    """Each line's ink (`[:, 0]`) and coloured ink (`[:, 1]`) in `PROFILE_BINS` slices, from left to right."""
    if page["id"] not in _ink_cache:
        _ink_cache[page["id"]] = measure_ink(page, line_boxes(page))
    return _ink_cache[page["id"]][1]


def kraken_device():
    if KRAKEN_DEVICE != "auto":
        return KRAKEN_DEVICE
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def kraken_features(page):
    """Each line's least sure character, its share of characters Kraken was unsure of (below 0.5), and how much its
    confidences vary: a stretch in another hand, smaller or cramped, often reads worse than the rest."""
    out = np.full((len(page["lines"]), len(KRAKEN_CLUES)), np.nan)
    for k, read in enumerate(KRAKEN.get(page["id"]) or []):
        if read and read["c"]:
            c = np.array(read["c"])
            out[k] = [c.min(), np.mean(c < 0.5), c.std()]
    return out


def kraken_file(address):
    """A Kraken model's file: the path itself, or the model downloaded once from its address into kraken_models/."""
    if not address.startswith("http"):
        if not Path(address).exists():
            raise FileNotFoundError(f"no Kraken model at {address}")
        return Path(address)
    parts = [part for part in urllib.parse.urlparse(address).path.split("/") if part and part != "content"]
    path = Path("kraken_models") / (parts[-1] if parts else "model.mlmodel")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        print(f"downloading {address} ...")
        urllib.request.urlretrieve(address, path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    return path


@cache
def kraken_model():
    """The reading model (KRAKEN_MODEL), loaded once, and its settings."""
    from kraken.configs import RecognitionInferenceConfig
    from kraken.ketos.util import to_ptl_device
    from kraken.tasks import RecognitionTaskModel

    accelerator, device = to_ptl_device(kraken_device())
    config = RecognitionInferenceConfig(accelerator=accelerator, device=device)
    return RecognitionTaskModel.load_model(kraken_file(KRAKEN_MODEL)), config


def kraken_read(model, config, page):
    """For each of the page's lines, Kraken's text and its characters' left edges and confidences (None for a line
    without a polygon and a baseline)."""
    from kraken.containers import BaselineLine, Segmentation

    read = [None] * len(page["lines"])
    lines = [
        BaselineLine(
            id=str(k),
            baseline=[(int(x), int(y)) for x, y in line["baseline"]],
            boundary=[(int(x), int(y)) for x, y in line["polygon"]],
        )
        for k, line in enumerate(page["lines"])
        if line.get("polygon") and len(line.get("baseline") or []) >= 2
    ]
    if not lines:
        return read
    segmentation = Segmentation(
        type="baselines",
        imagename=page["image_path"],
        text_direction="horizontal-lr",
        script_detection=False,
        lines=lines,
    )
    with Image.open(page["image_path"]) as image, warnings.catch_warnings():
        # Kraken's geometry divides by zero where a line's outline runs parallel to its baseline: harmless, and it
        # would print a warning for every such line.
        warnings.simplefilter("ignore", RuntimeWarning)
        for line, record in zip(lines, model.predict(image, segmentation, config), strict=True):
            lefts = []
            for cut in record.cuts:
                xs = [x for x, _ in cut if np.isfinite(x)]
                lefts.append(round(float(min(xs)), 1) if xs else None)
            read[int(line.id)] = {
                "t": record.prediction,
                "x": lefts,
                "c": [round(float(c), 3) if np.isfinite(c) else 0.0 for c in record.confidences],
            }
    return read


@cache
def kraken_segmenter():
    """The layout model (KRAKEN_SEGMENTATION_MODEL, or Kraken's default), loaded once, and its settings."""
    from kraken.configs import SegmentationInferenceConfig
    from kraken.ketos.util import to_ptl_device
    from kraken.tasks import SegmentationTaskModel

    accelerator, device = to_ptl_device(kraken_device())
    config = SegmentationInferenceConfig(accelerator=accelerator, device=device)
    path = kraken_file(KRAKEN_SEGMENTATION_MODEL) if KRAKEN_SEGMENTATION_MODEL else None
    return SegmentationTaskModel.load_model(path), config


def layout_features(page, boxes, columns):
    n = len(boxes)
    out = np.full((n, len(LAYOUT)), np.nan)
    if not n:
        return out
    usual = max(float(np.median(boxes[:, 3] - boxes[:, 1])), 1.0)
    n_columns = int(columns.max()) + 1
    for column in range(n_columns):
        members = np.flatnonzero(columns == column)
        left, right = np.median(boxes[members, 0]), np.median(boxes[members, 2])
        span = max(right - left, 1.0)
        for k, index in enumerate(members):
            x0, y0, x1, y1 = boxes[index]
            line = page["lines"][index]
            indent_left, indent_right = (x0 - left) / usual, (right - x1) / usual
            gap_above = (y0 - boxes[members[k - 1], 3]) / usual if k > 0 else np.nan
            gap_below = (boxes[members[k + 1], 1] - y1) / usual if k + 1 < len(members) else np.nan
            out[index] = [
                y0 / page["height"],
                y1 / page["height"],
                x0 / page["width"],
                x1 / page["width"],
                (x1 - x0) / span,
                indent_left,
                indent_right,
                min(indent_left, indent_right),
                (y1 - y0) / usual,
                gap_above,
                gap_below,
                k / max(len(members) - 1, 1),
                min(len(members) - 1 - k, 15),
                min(k, 15),
                min(n - 1 - index, 20),
                float(k == len(members) - 1),
                column,
                n_columns,
                np.nan if VISUAL_ONLY else len(line["text"]) / max((x1 - x0) / usual, 1.0),
                np.nan if VISUAL_ONLY else line.get("confidence", np.nan),
            ]
    return out


def line_boxes(page):
    """Each line's box `[x0, y0, x1, y1]`, from its polygon; a line with a baseline only gets the page's usual line
    height above its baseline."""
    raw = []
    for line in page["lines"]:
        points = line.get("polygon") or line["baseline"]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        raw.append((min(xs), min(ys), max(xs), max(ys), bool(line.get("polygon"))))
    heights = [b[3] - b[1] for b in raw if b[4] and b[3] > b[1]]
    usual = float(np.median(heights)) if heights else page["height"] / 50
    boxes = [(b[0], b[1] if b[4] else b[3] - usual, b[2], b[3]) for b in raw]
    return np.array(boxes, dtype=float).reshape(-1, 4)


def line_flags(page):
    """Each line's number of letters (a fragment has few), and whether it ends a text ("… amen", "… et cetera")."""
    if VISUAL_ONLY:
        return np.zeros(len(page["lines"])), np.zeros(len(page["lines"]))
    letters = np.array([len(re.sub(r"\W", "", line["text"])) for line in page["lines"]], dtype=float)
    ends = np.array([bool(END_OF_TEXT.search(text.words(line["text"]))) for line in page["lines"]], dtype=float)
    return letters, ends


def mean_of(values):
    """The mean of the values that aren't missing; missing when all are."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) else np.nan


def measure_ink(page, boxes):
    """Each line's ink and script measures, from the page's image (`ink_features` keeps them), and its ink and coloured
    ink in `PROFILE_BINS` slices from left to right (`ink_profile`)."""
    ndimage = _ndimage()

    out = np.full((len(boxes), len(INK) + len(STYLE) + len(SCRIPT_MEASURES)), np.nan)
    profile = np.zeros((len(boxes), 2, PROFILE_BINS))
    if not len(boxes):
        return out, profile
    with Image.open(page["image_path"]) as image:
        image.draft("RGB", (image.width // 2, image.height // 2))  # a JPEG decoded at a smaller size: faster
        image = image.convert("RGB")
        scale = image.height / page["height"]
        hsv = np.asarray(image.convert("HSV")).astype(int)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    page_saturation, page_value = np.median(saturation), np.median(value)
    usual = max(float(np.median(boxes[:, 3] - boxes[:, 1])) * scale, 1.0)  # the usual line height, in pixels here
    for index, (x0, y0, x1, y1) in enumerate(boxes * scale):
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(np.ceil(x1)) + 1, hsv.shape[1]), min(int(np.ceil(y1)) + 1, hsv.shape[0])
        if x1 <= x0 or y1 <= y0:
            continue
        s, v, h = saturation[y0:y1, x0:x1], value[y0:y1, x0:x1], hue[y0:y1, x0:x1]
        coloured = (s > page_saturation + 70) & (v > 60)
        ink = (v < page_value - 50) | coloured
        n_ink = max(int(ink.sum()), 1)
        red = coloured & ((h < 20) | (h > 230))
        lightness = v[ink].mean() / page_value if ink.any() else np.nan
        out[index, : len(INK)] = [ink.mean(), coloured.sum() / n_ink, red.sum() / n_ink, lightness]
        slices = np.minimum(np.arange(x1 - x0) * PROFILE_BINS // (x1 - x0), PROFILE_BINS - 1)
        profile[index, 0] = np.bincount(slices, weights=ink.sum(axis=0), minlength=PROFILE_BINS)
        profile[index, 1] = np.bincount(slices, weights=coloured.sum(axis=0), minlength=PROFILE_BINS)
        if ink.any():  # the writing: strokes are runs of ink along each row of pixels
            runs = max(int(ink[:, 0].sum() + (ink[:, 1:] & ~ink[:, :-1]).sum()), 1)
            rows = ink.sum(axis=1)
            out[index, len(INK) : len(INK) + len(STYLE)] = [
                ink.sum() / runs / usual,
                (ink.size - ink.sum()) / runs / usual,
                np.mean(rows >= 0.5 * rows.max()),
                (rows * np.arange(len(rows))).sum() / rows.sum() / len(rows),
            ]
            out[index, len(INK) + len(STYLE) :] = script_measures(ink, v, rows, usual, page_value, ndimage)
    return out, profile


def neighbours(page):
    """Each line's nearest line above and below it on the page (-1 when none) among the lines that overlap it
    sideways by at least half the narrower one's width: the lines of its own column, so that a note in the margin,
    which Kraken may list between two lines of the text, is nobody's neighbour but another note's."""
    if page["id"] not in _neighbour_cache:
        boxes = line_boxes(page)
        n = len(boxes)
        above, below = np.full(n, -1), np.full(n, -1)
        if n:
            x0, y0, x1, y1 = boxes.T
            middle, width = (y0 + y1) / 2, np.maximum(x1 - x0, 1.0)
            for k in range(n):
                overlap = np.minimum(x1, x1[k]) - np.maximum(x0, x0[k])
                column = overlap >= 0.5 * np.minimum(width, width[k])
                column[k] = False
                up, down = np.flatnonzero(column & (middle < middle[k])), np.flatnonzero(column & (middle > middle[k]))
                if len(up):
                    above[k] = up[np.argmax(middle[up])]
                if len(down):
                    below[k] = down[np.argmin(middle[down])]
        _neighbour_cache[page["id"]] = above, below
    return _neighbour_cache[page["id"]]


def neighbours_text(page, offset):
    """For each line of the page, the folded text of the line `offset` lines away (empty past the page's edges)."""
    texts = [normalized_words(line["text"]) for line in page["lines"]]
    pad = [""] * min(abs(offset), len(texts))
    return pad + texts[:offset] if offset < 0 else texts[offset:] + pad


def normalized_words(line_text):
    """A line's CATMuS-folded words, each read through `DICTIONARY`."""
    return " ".join(DICTIONARY.get(t, t) for t in catmus_tokens(line_text))


def page_features(page, text_score):
    own = np.column_stack([base_features(page), text_score])
    names = BASE + TEXT
    picked = own[:, [names.index(name) for name in CONTEXT]]
    above, below = neighbours(page)
    twice = {-1: above, 1: below}
    twice[-2] = np.where(above >= 0, above[np.maximum(above, 0)], -1) if len(above) else above
    twice[2] = np.where(below >= 0, below[np.maximum(below, 0)], -1) if len(below) else below
    shifted = [taken(picked, twice[offset]) for offset in OFFSETS]
    edges = []  # how a line differs from the line above, and the line below: its text scores, script, ink, size
    for name in EDGE_SOURCES:
        score = own[:, names.index(name)]
        edges += [score - taken(score, above), score - taken(score, below)]
    parts = [own, page_relative(own, names), around(own, names, above, below)]
    if SCRIPT_CLUES:
        parts.append(script_change(own, names, above, below))
    parts += [*shifted, np.column_stack(edges)]
    return np.hstack(parts)


def page_rank(values, highest_first=True):
    """Each line's rank on its page (0 for the first), as a share of the page's lines; missing values rank last."""
    filled = np.where(np.isnan(values), -np.inf if highest_first else np.inf, values)
    rank = np.empty(len(values))
    rank[np.argsort(-filled if highest_first else filled, kind="stable")] = np.arange(len(values))
    return rank / max(len(values) - 1, 1)


def page_relative(own, names):
    """`PAGE_RELATIVE`: the lines' text scores and confidence against their page's."""

    def known(values):
        return values[np.isfinite(values)]

    columns = []
    for name in TEXT:
        score = own[:, names.index(name)]
        best = known(score).max() if len(known(score)) else np.nan
        median = np.median(known(score)) if len(known(score)) else np.nan
        columns += [page_rank(score), score / (best + 1e-9), score - best, score - median]
    confidence = own[:, names.index("confidence")]
    median = np.median(known(confidence)) if len(known(confidence)) else np.nan
    columns += [confidence - median, page_rank(confidence, highest_first=False)]
    return np.column_stack(columns)


def page_score(p, model="chosen"):
    """How likely the page holds a colophon (0 to 1): the page model's, or else its best line's probability."""
    model = PAGE_MODEL if model == "chosen" else model
    signals = page_signals(p)
    return float(model.predict_proba(signals[None])[0, 1]) if model is not None else float(signals[0])


def page_signals(p):
    """The numbers the page decision reads, from a page's line probabilities."""
    if not len(p):
        return np.zeros(len(PAGE_SIGNALS))
    p_in = p[:, FIRST] + p[:, INSIDE]
    best = np.sort(p_in)[::-1]
    return np.array(
        [
            best[0],
            best[:3].mean(),
            p[:, FIRST].max(),
            p[:, 3].max(),
            p[:, 4].max(),
            np.mean(p_in >= 0.5),
            np.sum(p_in >= 0.8),
            len(p),
            int(np.argmax(p_in)) / max(len(p) - 1, 1),
        ]
    )


def raw_outputs(line_model, tagger, page, score):
    """A page's lines' probabilities from boosting, then from the sequence model (missing without it), then their
    text scores."""
    X = page_features(page, score)
    boosting = three_columns(line_model, X)
    sequence = tagger_probabilities(tagger, X) if tagger is not None else np.full((len(X), 3), np.nan)
    return np.column_stack([boosting, sequence, score])


def runs_of(p, threshold, max_boxes):
    p_in = p[:, FIRST] + p[:, INSIDE]
    runs = []
    for index in np.flatnonzero(p_in >= threshold):
        starts = p[index, FIRST] > 0.5 and p[index, FIRST] > p[index, INSIDE]
        if runs and index - runs[-1][-1] <= 2 and not starts:
            runs[-1].extend(range(runs[-1][-1] + 1, index + 1))
        else:
            runs.append([index])
    if not runs and len(p_in):
        best = int(np.argmax(p_in))
        run = [best]
        while run[0] > 0 and p_in[run[0] - 1] >= threshold / 2:
            run.insert(0, run[0] - 1)
        while run[-1] + 1 < len(p_in) and p_in[run[-1] + 1] >= threshold / 2:
            run.append(run[-1] + 1)
        runs = [run]
    runs.sort(key=lambda run: -p_in[run].mean())
    return runs[:max_boxes]


def script_change(own, names, above, below):
    """`SCRIPT_CHANGE`: distances between lines' scripts, each measure on the page's scale (median 0, spread 1)."""
    columns = [names.index(name) for name in STYLE + SCRIPT_MEASURES]
    values = own[:, columns]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(values, axis=0)
        spread = np.nanpercentile(values, 75, axis=0) - np.nanpercentile(values, 25, axis=0)
        z = (values - median) / np.where(np.isfinite(spread) & (spread > 0), spread, 1.0)

        def distance(a, b):
            return np.sqrt(np.nanmean((a - b) ** 2, axis=1))

        return np.column_stack([distance(z, 0.0), distance(z, taken(z, above)), distance(z, taken(z, below))])


def script_features(page):
    """Each line's `SCRIPT_MEASURES`."""
    if page["id"] not in _ink_cache:
        _ink_cache[page["id"]] = measure_ink(page, line_boxes(page))
    return _ink_cache[page["id"]][0][:, len(INK) + len(STYLE) :]


def script_measures(ink, v, rows, usual, page_value, ndimage):
    """`SCRIPT_MEASURES` of one line: its strokes' directions (where the ink's edges are strongest), the share of its
    ink above and below the band of its small letters, its letter shapes (connected ink) per line height and their
    size, how much its ink's darkness varies, and how much its strokes' widths vary."""
    if min(v.shape) < 2:  # a sliver of a line: too thin to measure
        return [np.nan] * len(SCRIPT_MEASURES)
    gy, gx = np.gradient(v.astype(float))
    strength = np.hypot(gx, gy)
    edges = strength > np.percentile(strength, 80) if strength.any() else np.zeros_like(ink)
    angle = (np.degrees(np.arctan2(gy[edges], gx[edges])) + 180) % 180
    directions = np.bincount(
        np.minimum((angle // (180 / DIRECTIONS)).astype(int), DIRECTIONS - 1),
        weights=strength[edges],
        minlength=DIRECTIONS,
    )
    directions = directions / directions.sum() if directions.sum() > 0 else np.full(DIRECTIONS, np.nan)
    core = np.flatnonzero(rows >= 0.5 * rows.max())
    total = max(rows.sum(), 1)
    above, below = rows[: core[0]].sum() / total, rows[core[-1] + 1 :].sum() / total
    labels, shapes = ndimage.label(ink)
    sizes = np.bincount(labels.ravel())[1:] if shapes else np.zeros(0)
    sizes = sizes[sizes >= 4]  # specks aren't letters
    widths = np.diff(np.flatnonzero(np.diff(np.pad(ink.astype(int), ((0, 0), (1, 1))).ravel())))[::2]
    return [
        *directions,
        above,
        below,
        len(sizes) / max(ink.shape[1] / usual, 1.0),
        np.median(sizes) / usual**2 if len(sizes) else np.nan,
        v[ink].std() / page_value,
        widths.std() / widths.mean() if len(widths) > 1 and widths.mean() > 0 else np.nan,
    ]


def segment_and_read(image_path, page_id=None, manuscript=None):
    """A page, as the task gives its pages, from an image: Kraken's lines, in its reading order, with their text."""
    ensure_kraken()
    image_path = Path(image_path)
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        segmenter, config = kraken_segmenter()
        segmentation = segmenter.predict(image, config)
        if VISUAL_ONLY:  # the lines' places are enough
            records = [None] * len(segmentation.lines)
        else:
            model, read_config = kraken_model()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                records = list(model.predict(image, segmentation, read_config))
        width, height = image.size
    page = {
        "id": page_id or f"image-{image_path.stem}",
        "manuscript": manuscript or f"image-{image_path.stem}",
        "image_path": str(image_path),
        "width": width,
        "height": height,
        "colophons": [],
        "lines": [],
    }
    read = []
    for line, record in zip(segmentation.lines, records, strict=True):
        if record is None:
            page["lines"].append(
                {
                    "text": "",
                    "baseline": [list(map(float, point)) for point in line.baseline],
                    "polygon": [list(map(float, point)) for point in line.boundary] if line.boundary else None,
                    "confidence": None,
                }
            )
            continue
        confidences = [float(c) for c in record.confidences if np.isfinite(c)]
        page["lines"].append(
            {
                "text": record.prediction,
                "baseline": [list(map(float, point)) for point in line.baseline],
                "polygon": [list(map(float, point)) for point in line.boundary] if line.boundary else None,
                "confidence": float(np.mean(confidences)) if confidences else None,
            }
        )
        lefts = [min((x for x, _ in cut if np.isfinite(x)), default=None) for cut in record.cuts]
        read.append({"t": record.prediction, "x": lefts, "c": [round(c, 3) for c in confidences]})
    if read:
        KRAKEN[page["id"]] = read
    return page


def span_text_columns(chances):
    rank = np.argsort(np.argsort(-chances)) / max(len(chances) - 1, 1)
    return np.column_stack([chances, chances - chances.max(), rank])


def span_texts(page, spans):
    """Each span's text as one, in lower case without diacritics, its edges marked."""
    lines = [
        "".join(c for c in unicodedata.normalize("NFD", line["text"].lower()) if not unicodedata.combining(c))
        for line in page["lines"]
    ]

    def first(k):
        return " ".join(lines[k].split()[:3])

    def last(k):
        return " ".join(lines[k].split()[-3:])

    def edges(i, j):
        before = last(i - 1) if i else ""
        after = first(j + 1) if j + 1 < len(lines) else ""
        return f" ⟨s {first(i)} ⟩ ⟨e {last(j)} ⟩ ⟨b {before} ⟩ ⟨a {after} ⟩"

    return [" ".join(lines[i : j + 1]) + edges(i, j) for i, j in spans]


def spans_of(page, p, text_model=None):
    """The page's candidate spans `(first, last)`, and each one's clues (a row of `SPAN`, then `SPAN_TEXT`'s, from the
    span text model `text_model`)."""
    spans, X = spans_with(page, p, base_features(page))
    return spans, with_span_text(page, spans, X, text_model)


def spans_with(page, p, base):
    """`spans_of`, with the page's clues (`base_features`) given."""
    n = len(page["lines"])
    if not n:
        return [], np.zeros((0, len(SPAN)))
    clue = {name: base[:, BASE.index(name)] for name in LAYOUT + WORDS + INK + STYLE}
    p_in = p[:, FIRST] + p[:, INSIDE]
    t, c = p[:, 3], p[:, 4]  # the lines' text scores, own and with context
    best = int(np.argmax(p_in))
    seeds = np.argsort(-p_in)[:SEEDS]
    spans = sorted(
        {(i, j) for s in seeds for i in range(max(0, s - MAX_SPAN + 1), s + 1) for j in range(s, min(n, i + MAX_SPAN))}
    )
    page_coloured, page_red = np.nanmedian(clue["coloured_ink"]), np.nanmedian(clue["red_ink"])
    rows = []
    for i, j in spans:
        q = p_in[i : j + 1]
        rows.append(
            [
                j - i + 1,
                len(set(clue["column"][i : j + 1])),
                q.mean(),
                q.min(),
                q.max(),
                q[0],
                q[-1],
                p[i, FIRST],
                _max(p[i + 1 : j + 1, FIRST]),
                p_in[i - 1] if i >= 1 else 0.0,
                p_in[i - 2] if i >= 2 else 0.0,
                p_in[j + 1] if j + 1 < n else 0.0,
                p_in[j + 2] if j + 2 < n else 0.0,
                p_in[best] - q.max(),
                float(i <= best <= j),
                clue["gap_above"][i],
                clue["gap_below"][j],
                _max(clue["gap_above"][i + 1 : j + 1]),
                np.nansum(clue["keyword_exact"][i : j + 1]),
                _max(clue["keyword_closest"][i : j + 1]),
                np.nansum(clue["numerals"][i : j + 1]),
                np.nanmean(clue["coloured_ink"][i : j + 1]) - page_coloured,
                np.nanmean(clue["red_ink"][i : j + 1]) - page_red,
                np.nanmean(clue["height"][i : j + 1]),
                np.nanmean(clue["width_in_column"][i : j + 1]),
                np.nanmean(clue["indented_both_sides"][i : j + 1]),
                clue["top"][i],
                clue["lines_to_page_end"][j],
                t[i : j + 1].mean(),
                t[i : j + 1].min(),
                c[i : j + 1].mean(),
                t[i - 1] if i >= 1 else 0.0,
                t[j + 1] if j + 1 < n else 0.0,
                q[0] - (p_in[i - 1] if i >= 1 else 0.0),
                q[-1] - (p_in[j + 1] if j + 1 < n else 0.0),
                t[i] - (t[i - 1] if i >= 1 else 0.0),
                t[j] - (t[j + 1] if j + 1 < n else 0.0),
            ]
        )
    return spans, np.array(rows, dtype=float)


def taken(values, indices):
    """`values` at `indices`, missing where an index is -1."""
    out = np.full((len(indices),) + values.shape[1:], np.nan)
    present = indices >= 0
    out[present] = values[indices[present]]
    return out


def three_columns(model, X):
    """The probabilities of OUT, FIRST and INSIDE, also when train lacked one of them."""
    out = np.zeros((len(X), 3))
    if len(X):
        out[:, model.classes_] = model.predict_proba(X)
    return out


def with_span_text(page, spans, X, text_model):
    """The spans' clues with `SPAN_TEXT`'s added (missing without a span text model)."""
    if not SPAN_TEXT:
        return X
    if not spans:
        return np.zeros((0, len(SPAN) + len(SPAN_TEXT)))
    if text_model is None:
        return np.column_stack([X, np.full((len(X), len(SPAN_TEXT)), np.nan)])
    return np.column_stack([X, span_text_columns(text_model.chance(span_texts(page, spans)))])


def word_features(page):
    if VISUAL_ONLY:
        return np.full((len(page["lines"]), len(WORDS)), np.nan)
    out = []
    for line in page["lines"]:
        folded = normalized_words(line["text"])
        all_words = folded.split()
        words = [w for w in all_words if len(w) >= 3]
        close = [closeness(w) for w in words]
        out.append(
            [
                float(colophons.has_colophon_word(line["text"])),
                max(close, default=0.0),
                sum(c >= 0.8 for c in close),
                max((closeness(w, ("incipit", "incipiunt")) for w in words), default=0.0),
                sum(bool(NUMERAL.match(w)) for w in all_words),
                len(words),
                sum(bool(regex.search(folded)) for regex in KEYWORD_REGEXES),
                abbreviation_density(line["text"]),
                sum(word in VOCABULARY for word in set(all_words)),
                sum(VOCABULARY.get(word, 0.0) for word in set(all_words)),
                capitals_share(line["text"]),
                formula_likeness(line["text"]),
                float(bool(END_OF_TEXT_WORDS.search(catmus_words(line["text"])))),
            ]
        )
    return np.array(out, dtype=float).reshape(-1, len(WORDS))


def word_starts(page, k, box):
    """The line's words, each with where it starts on the page and Kraken's mean confidence in it: from Kraken's
    characters when it read the line, else estimated from the share of the line's letters before the word."""
    read = (KRAKEN.get(page["id"]) or [None] * (k + 1))[k] if KRAKEN else None
    if read and read["x"] and len(read["x"]) == len(read["t"]):
        text, lefts, sure = read["t"], read["x"], read["c"]
        out = []
        for match in re.finditer(r"\S+", text):
            x = next((lefts[i] for i in range(match.start(), match.end()) if lefts[i] is not None), None)
            x = x if x is not None and np.isfinite(x) else None
            out.append((match.group(), x, float(np.mean(sure[match.start() : match.end()]))))
        if all(x is not None for _, x, _ in out):
            return out
    text = page["lines"][k]["text"]
    letters = np.cumsum([0] + [0 if unicodedata.combining(c) else 1 for c in text])
    total = max(int(letters[-1]), 1)
    return [
        (match.group(), box[0] + letters[match.start()] / total * (box[2] - box[0]), np.nan)
        for match in re.finditer(r"\S+", text)
    ]


# Reading a model file.


def _decode(value, arrays):
    """A value of the model file's JSON, with its arrays, patterns, tuples, sets and models made again."""
    if isinstance(value, list):
        return [_decode(v, arrays) for v in value]
    if not isinstance(value, dict):
        return value
    if "__array__" in value:
        return arrays[value["__array__"]]
    if "__regex__" in value:
        return re.compile(value["__regex__"], value["flags"])
    if "__tuple__" in value:
        return tuple(_decode(v, arrays) for v in value["__tuple__"])
    if "__set__" in value:
        return {_decode(v, arrays) for v in value["__set__"]}
    if "__pairs__" in value:
        return {_decode(k, arrays): _decode(v, arrays) for k, v in value["__pairs__"]}
    if "__trees__" in value:
        return Trees(value["__trees__"], arrays)
    if "__scaler__" in value:
        scaler = Scaler.__new__(Scaler)
        for key in ("median", "spread", "missing"):
            setattr(scaler, key, arrays[value["__scaler__"][key]])
        return scaler
    return {k: _decode(v, arrays) for k, v in value.items()}


class ColophonModel:
    """A model exported by colophons_pipeline.ipynb. Call it with a page: an ALTO or PAGE XML file (its lines and
    text, its image beside it), a page dict as the task gives them (`image_path` and `lines` with `text`, `baseline`
    and `polygon`), or an image's path (Kraken finds and reads its lines).

    For images, Kraken uses the models the notebook was trained with unless given others here: `reading_model` and
    `segmentation_model` are a model file's path or its address ("" for Kraken's default layout model), `device`
    "auto", "mps", "cuda:0" or "cpu"."""

    def __init__(self, path, reading_model=None, segmentation_model=None, device=None):
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        spec = json.loads(bytes(arrays.pop("__json__")).decode("utf-8"))
        if spec["format"] != FORMAT:
            raise ValueError(f"{path} has the model file layout {spec['format']}; this module reads {FORMAT}")
        state = {**OPTIONAL_STATE, **{name: _decode(value, arrays) for name, value in spec["state"].items()}}
        missing = [name for name in STATE_NAMES if name not in state]
        if missing:
            raise ValueError(f"{path} lacks {missing}: export it again with the notebook that matches this module")
        for name, value in (
            ("KRAKEN_MODEL", reading_model),
            ("KRAKEN_SEGMENTATION_MODEL", segmentation_model),
            ("KRAKEN_DEVICE", device),
        ):
            if value is not None:
                state[name] = value
        globals().update(state)
        kraken_model.cache_clear()  # Kraken's models are loaded again, as they may have changed
        kraken_segmenter.cache_clear()
        self.text_tools = None if spec["text_tools"] is None else TextTools(spec["text_tools"], arrays)
        self.seeds = [
            SimpleNamespace(
                text=[Logistic(t, arrays) for t in seed["text"]] if seed["text"] else None,
                line_model=Trees(seed["line_model"], arrays),
                tagger=(SequenceTagger(seed["tagger"], arrays), _decode(seed["scaler"], arrays))
                if seed["tagger"]
                else None,
            )
            for seed in spec["seeds"]
        ]
        self.span_model = _decode(spec["span_model"], arrays)
        if self.span_model is not None and spec.get("span_text"):
            self.span_model.span_text = SpanText(spec["span_text"], arrays)
        self.edge_models = _decode(spec["edge_models"], arrays)
        self.info = spec["info"]

    def probabilities(self, page):
        """The page's lines' probabilities (OUT, FIRST, INSIDE), then their two text scores."""
        global _text_summary
        n = len(page["lines"])
        if self.text_tools is not None:
            own_rows, context_rows, summary = self.text_tools.page(page)
        else:
            own_rows = context_rows = None
            summary = np.zeros((n, SUMMARY))
        _text_summary = summary
        _text_rows[page["id"]] = (0, n)
        outputs = []
        for seed in self.seeds:
            if seed.text is None:
                score = np.zeros((n, len(TEXT)))
            else:
                score = np.column_stack([seed.text[0].chance(own_rows), seed.text[1].chance(context_rows)])
            outputs.append(combined(raw_outputs(seed.line_model, seed.tagger, page, score)))
        return np.mean(outputs, axis=0)

    def __call__(self, source):
        page = page_from(source)
        try:
            if KRAKEN_CLUES and page["id"] not in KRAKEN and page["lines"]:
                KRAKEN[page["id"]] = kraken_read(*kraken_model(), page)
            if not page["lines"]:
                p, runs, regions, candidates, score = np.zeros((0, 3 + len(TEXT))), [], [], [], 0.0
            else:
                p = self.probabilities(page)
                runs = chosen_runs(page, p, self.span_model, edges=self.edge_models)
                regions = cut_boxes(page, p, runs)
                candidates = candidate_boxes(page, p, self.span_model)
                score = page_score(p)
        finally:
            for cache_ in (_base_cache, _neighbour_cache, _ink_cache, _text_rows, KRAKEN):
                cache_.pop(page["id"], None)
        p_in = p[:, FIRST] + p[:, INSIDE] if len(p) else np.zeros(0)
        boxes = line_boxes(page)
        colophon_page = score >= PAGE_THRESHOLD
        found = [
            {
                "box": region["box"],
                "first_line": int(run[0]),
                "last_line": int(run[-1]),
                "text": "\n".join(page["lines"][k]["text"] for k in run),
            }
            for run, region in zip(runs, regions, strict=False)
            if len(run)
        ]
        return {
            "width": page["width"],
            "height": page["height"],
            "page_score": round(float(score), 4),
            "colophon_page": bool(colophon_page),
            "colophons": found if colophon_page else [],
            "best_boxes": [c["box"] for c in found],
            "candidates": candidates,
            "lines": [
                {
                    "text": line["text"],
                    "box": [round(float(v), 1) for v in boxes[k]],
                    "probability": round(float(p_in[k]), 4),
                }
                for k, line in enumerate(page["lines"])
            ],
        }


# Pages from images and XML files.


def _points(value):
    """Points from "x1,y1 x2,y2 ..." or "x1 y1 x2 y2 ..."."""
    numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", value or "")]
    return [[numbers[k], numbers[k + 1]] for k in range(0, len(numbers) - 1, 2)]


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def xml_lines(path):
    """An ALTO or PAGE XML file's lines (baseline, outline, text) in the file's order, the name of its image, and the
    image's size as the file gives it (None where it doesn't)."""
    root = ET.parse(path).getroot()
    lines, image_name, width, height = [], None, None, None
    for element in root.iter():
        tag = _local(element.tag)
        if tag == "fileName" and element.text:  # ALTO
            image_name = element.text.strip()
        elif tag == "Page":
            image_name = element.get("imageFilename") or image_name  # PAGE
            width = element.get("imageWidth") or element.get("WIDTH")
            height = element.get("imageHeight") or element.get("HEIGHT")
        elif tag == "TextLine":
            baseline = _points(element.get("BASELINE"))
            polygon, words = None, []
            for child in element.iter():
                ctag = _local(child.tag)
                if ctag == "Polygon" and child.get("POINTS"):  # ALTO
                    polygon = _points(child.get("POINTS"))
                elif ctag == "String":
                    words.append(child.get("CONTENT", ""))
                elif ctag == "Coords" and polygon is None:  # PAGE: the line's own outline comes first
                    polygon = _points(child.get("points"))
                elif ctag == "Baseline":
                    baseline = _points(child.get("points"))
            line_text = " ".join(words)
            for child in element:
                if _local(child.tag) == "TextEquiv":  # PAGE: the line's own text
                    unicode = next((c for c in child.iter() if _local(c.tag) == "Unicode"), None)
                    line_text = (unicode.text or "") if unicode is not None else line_text
            if baseline:
                lines.append({"text": line_text, "baseline": baseline, "polygon": polygon, "confidence": None})
    size = (float(width), float(height)) if width and height else None
    return lines, image_name, size


def _xml_page(path):
    """A page from ALTO or PAGE XML: its lines (baseline, outline, text) in the file's order, and its image."""
    lines, image_name, _ = xml_lines(path)
    image_path = Path(image_name) if image_name else None
    if image_path is not None and not image_path.is_absolute():
        image_path = Path(path).parent / image_path
    if image_path is None or not image_path.exists():
        raise FileNotFoundError(f"{path}: its image ({image_name}) isn't there")
    with Image.open(image_path) as image:
        width, height = image.size
    return {"image_path": str(image_path), "width": width, "height": height, "lines": lines}


def page_from(source):
    """A page in the task's form from an ALTO or PAGE XML file, a page dict, or an image's path (with Kraken)."""
    page_id = f"input-{uuid.uuid4().hex[:8]}"
    if isinstance(source, dict):
        page = {"manuscript": page_id, **source, "id": page_id}
        page["image_path"] = str(page.get("image_path") or page.get("image"))
        if "width" not in page or "height" not in page:
            with Image.open(page["image_path"]) as image:
                page["width"], page["height"] = image.size
    elif Path(source).suffix.lower() == ".xml":
        page = {"id": page_id, "manuscript": page_id, **_xml_page(source)}
    else:
        page = segment_and_read(Path(source), page_id=page_id, manuscript=page_id)
    page.setdefault("colophons", [])
    return page


def find_colophons(model_path, source):
    """One page's colophons with the model in `model_path` (loaded once, then kept)."""
    if model_path not in _models:
        _models[model_path] = ColophonModel(model_path)
    return _models[model_path](source)


_models = {}

if __name__ == "__main__":
    model = ColophonModel(sys.argv[1])
    for item in sys.argv[2:]:
        print(json.dumps({item: model(item)}, ensure_ascii=False))
