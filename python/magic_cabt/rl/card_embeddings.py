"""Cached semantic card oracle-text embedding store for full-fidelity XMage RL.

Pulls structured card metadata + full rules/oracle text directly from XMage's
``all_card_data`` protocol command (covering all 28,000+ XMage cards with zero
external catalog drift), encodes each unique card ONCE via either:
  - ``sentence-transformers:sentence-transformers/all-MiniLM-L6-v2`` (384-dim,
    persisted in SQLite via ``magic_cabt.models.embeddings``), or
  - ``hash`` (dependency-free signed n-gram hash fallback for fast unit tests).

All lookups during live rollouts hit an O(1) in-memory dictionary so inference
adds negligible overhead even across parallel XMage rollout workers.
"""

from __future__ import annotations

import re
import threading
from typing import Dict, List, Optional

from magic_cabt.models.embeddings import make_embedding_provider

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

__all__ = [
    "STATIC_KEYWORD_NAMES",
    "CardEmbeddingStore",
    "format_card_oracle",
    "parse_card_keywords",
    "resolve_embedding_backend",
]

STATIC_KEYWORD_NAMES = (
    "flying",
    "first strike",
    "double strike",
    "deathtouch",
    "trample",
    "lifelink",
    "haste",
    "vigilance",
    "reach",
    "flash",
    "hexproof_or_ward",
    "indestructible",
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_PARENS_RE = re.compile(r"\([^)]*\)")
_OTHER_OBJ_KW_RE = re.compile(
    r"\b(?:creature|permanent|token|card|spell)s?\s+with\b[^.\n]*",
    re.I,
)
_KEYWORD_PATTERNS = (
    re.compile(r"\bflying\b", re.I),
    re.compile(r"\bfirst strike\b", re.I),
    re.compile(r"\bdouble strike\b", re.I),
    re.compile(r"\bdeathtouch\b", re.I),
    re.compile(r"\btrample\b", re.I),
    re.compile(r"\blifelink\b", re.I),
    re.compile(r"\bhaste\b", re.I),
    re.compile(r"\bvigilance\b", re.I),
    re.compile(r"\breach\b", re.I),
    re.compile(r"\bflash\b", re.I),
    re.compile(r"\b(?:hexproof|ward)\b", re.I),
    re.compile(r"\bindestructible\b", re.I),
)


def parse_card_keywords(rules_text):
    """Parse 12 static MTG keywords from card rules/oracle text as 0.0/1.0 floats."""
    if not rules_text:
        return [0.0] * len(STATIC_KEYWORD_NAMES)
    cleaned = _HTML_TAG_RE.sub(" ", str(rules_text))
    cleaned = _PARENS_RE.sub(" ", cleaned)
    cleaned = _OTHER_OBJ_KW_RE.sub(" ", cleaned)
    return [1.0 if pat.search(cleaned) else 0.0 for pat in _KEYWORD_PATTERNS]


def resolve_embedding_backend(spec):
    """Expand short aliases like ``minilm`` into provider specs."""
    key = str(spec or "hash").strip()
    if key.lower() in ("minilm", "all-minilm-l6-v2", "sentence-transformers"):
        return "sentence-transformers:sentence-transformers/all-MiniLM-L6-v2"
    return key


def format_card_oracle(card):
    """Build a canonical semantic description string for one XMage card dict."""
    if not isinstance(card, dict):
        return str(card or "")
    parts = []
    name = card.get("name")
    if name:
        parts.append(str(name))
    mana = card.get("manaCost")
    if mana:
        parts.append("cost %s" % mana)
    types = " ".join(
        str(x) for x in (card.get("supertypes") or []) + (card.get("types") or [])
    ).strip()
    subtypes = " ".join(str(x) for x in (card.get("subtypes") or [])).strip()
    if types:
        parts.append(("%s - %s" % (types, subtypes)) if subtypes else types)
    if card.get("power") is not None or card.get("toughness") is not None:
        parts.append("%s/%s" % (card.get("power"), card.get("toughness")))
    if card.get("loyalty") is not None:
        parts.append("loyalty %s" % card.get("loyalty"))
    rules = card.get("rulesText") or card.get("oracleText") or card.get("text")
    if rules:
        parts.append(str(rules).replace("\n", " "))
    return " | ".join(parts)


class CardEmbeddingStore(object):
    """Thread-safe O(1) cache mapping card names and option strings to vectors."""

    def __init__(self, backend="hash", dimension=384, cache_path=None):
        self.backend = resolve_embedding_backend(backend)
        self.provider = make_embedding_provider(
            self.backend, dimension=dimension, cache_path=cache_path
        )
        self.dimension = int(self.provider.dimension)
        self._lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self._card_meta = {}      # card_name -> dict
        self._card_vectors = {}   # card_name -> list[float]
        self._text_vectors = {}   # arbitrary text -> list[float]
        self._zero = [0.0] * self.dimension
        self._card_vectors_np = {}  # card_name -> np.ndarray(float32) or list[float]
        self._text_vectors_np = {}  # arbitrary text -> np.ndarray(float32) or list[float]
        self._zero_np = (
            np.zeros(self.dimension, dtype=np.float32)
            if np is not None
            else self._zero
        )

    def has_all_deck_cards(self, deck0=None, deck1=None):
        """True if every card name in ``deck0`` and ``deck1`` is already cached."""
        names = []
        for deck in (deck0, deck1):
            if not deck:
                continue
            for entry in deck:
                if isinstance(entry, dict):
                    cname = entry.get("name")
                    if cname:
                        names.append(str(cname))
                elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
                    names.append(str(entry[1]))
        if not names:
            return False
        return all(name in self._card_vectors for name in names)

    def ensure_decks_ingested(self, bridge, deck0=None, deck1=None):
        """Pull ``all_card_data`` only if any deck card is missing from cache."""
        if self.has_all_deck_cards(deck0, deck1):
            return 0
        return self.ingest_from_bridge(bridge)

    def ingest_cards(self, cards):
        """Batch-embed any unseen cards from an XMage ``all_card_data`` list."""
        unseen_names = []
        unseen_texts = []
        with self._lock:
            for card in cards or []:
                if not isinstance(card, dict):
                    continue
                name = card.get("name")
                if not name:
                    continue
                if name not in self._card_meta:
                    rules_text = str(
                        card.get("rulesText")
                        or card.get("oracleText")
                        or card.get("text")
                        or ""
                    )
                    self._card_meta[name] = {
                        "manaValue": _safe_float(card.get("manaValue"), 0.0),
                        "power": _safe_float(card.get("power"), 0.0),
                        "toughness": _safe_float(card.get("toughness"), 0.0),
                        "types": [str(t).upper() for t in (card.get("types") or [])],
                        "subtypes": [str(s).upper() for s in (card.get("subtypes") or [])],
                        "rulesText": rules_text,
                        "keywords": parse_card_keywords(rules_text),
                    }
                if name not in self._card_vectors:
                    unseen_names.append(name)
                    unseen_texts.append(format_card_oracle(card))
        if unseen_texts:
            with self._encode_lock:
                vectors = self.provider.encode_many(unseen_texts)
            with self._lock:
                for name, vec in zip(unseen_names, vectors):
                    fvec = [float(x) for x in vec]
                    self._card_vectors[name] = fvec
                    self._card_vectors_np[name] = (
                        np.asarray(fvec, dtype=np.float32) if np is not None else fvec
                    )
        return len(unseen_names)

    def ingest_from_bridge(self, bridge):
        """Pull ``all_card_data`` from an active XMage game and cache embeddings."""
        try:
            resp = bridge.request({"command": "all_card_data"})
        except Exception:
            return 0
        if not isinstance(resp, dict) or not resp.get("ok"):
            return 0
        return self.ingest_cards(resp.get("cards") or [])

    def card_meta(self, card_name):
        if not card_name:
            return {}
        return self._card_meta.get(card_name) or {}

    def card_vector(self, card_name, fallback_text=None):
        """Return cached semantic vector for ``card_name`` (O(1) fast path)."""
        if card_name:
            vec = self._card_vectors.get(card_name)
            if vec is not None:
                return vec
        text = fallback_text or card_name
        if not text:
            return self._zero
        return self.text_vector(text)

    def card_vector_np(self, card_name, fallback_text=None):
        """Return cached 1D ``np.float32`` vector for ``card_name`` (O(1) fast path)."""
        if card_name:
            vec = self._card_vectors_np.get(card_name)
            if vec is not None:
                return vec
            raw = self._card_vectors.get(card_name)
            if raw is not None:
                arr = np.asarray(raw, dtype=np.float32) if np is not None else raw
                self._card_vectors_np[card_name] = arr
                return arr
        text = fallback_text or card_name
        if not text:
            return self._zero_np
        return self.text_vector_np(text)

    def text_vector(self, text):
        key = str(text or "")
        if not key:
            return self._zero
        vec = self._text_vectors.get(key)
        if vec is not None:
            return vec
        with self._encode_lock:
            # Re-check after acquiring lock in case another worker encoded it.
            vec = self._text_vectors.get(key)
            if vec is not None:
                return vec
            encoded = [float(x) for x in self.provider.encode(key)]
        encoded_np = np.asarray(encoded, dtype=np.float32) if np is not None else encoded
        with self._lock:
            # Cap arbitrary non-card text cache to bound memory on long runs.
            if len(self._text_vectors) > 16000:
                self._text_vectors.clear()
                self._text_vectors_np.clear()
            self._text_vectors[key] = encoded
            self._text_vectors_np[key] = encoded_np
        return encoded

    def text_vector_np(self, text):
        """Return cached 1D ``np.float32`` vector for arbitrary ``text``."""
        key = str(text or "")
        if not key:
            return self._zero_np
        vec = self._text_vectors_np.get(key)
        if vec is not None:
            return vec
        raw = self.text_vector(key)
        vec = self._text_vectors_np.get(key)
        if vec is not None:
            return vec
        return np.asarray(raw, dtype=np.float32) if np is not None else raw

    def export_state(self):
        """Serialize cached card metadata & vectors for checkpoint portability."""
        with self._lock:
            return {
                "backend": self.backend,
                "dimension": self.dimension,
                "cardMeta": dict(self._card_meta),
                "cardVectors": dict(self._card_vectors),
            }

    def load_state(self, state):
        if not isinstance(state, dict):
            return
        with self._lock:
            for name, meta in (state.get("cardMeta") or {}).items():
                if isinstance(meta, dict):
                    entry = dict(meta)
                    kw = entry.get("keywords")
                    if (
                        not isinstance(kw, (list, tuple))
                        or len(kw) != len(STATIC_KEYWORD_NAMES)
                    ):
                        entry["keywords"] = parse_card_keywords(
                            entry.get("rulesText") or ""
                        )
                    self._card_meta[name] = entry
            for name, vec in (state.get("cardVectors") or {}).items():
                if len(vec) == self.dimension:
                    fvec = [float(x) for x in vec]
                    self._card_vectors[name] = fvec
                    self._card_vectors_np[name] = (
                        np.asarray(fvec, dtype=np.float32) if np is not None else fvec
                    )


def _safe_float(val, default=0.0):
    if isinstance(val, bool) or val is None:
        return float(default)
    try:
        return float(val)
    except (TypeError, ValueError):
        return float(default)
