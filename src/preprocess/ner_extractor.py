from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

class NERExtractor:
    def __init__(
        self,
        model_dir: str | Path,
        language: str,
        device,
        max_chars: int = 480,
    ):
        from transformers import (
            AutoModelForTokenClassification,
            AutoTokenizer,
            pipeline,
        )

        self.language = language
        self.max_chars = max_chars
        self.model_dir = str(model_dir)
        model_dir = str(model_dir)

        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForTokenClassification.from_pretrained(
            model_dir, local_files_only=True
        )
        dev_index = 0 if (getattr(device, "type", "cpu") == "cuda") else -1

        self.pipe = pipeline(
            task="token-classification",
            model=model,
            tokenizer=tokenizer,
            aggregation_strategy="simple",
            device=dev_index,
        )

    def _process_ents(self, ents) -> List[str]:
        out, seen = [], set()
        for e in ents:
            word = (e.get("word") or "").strip()
            if self.language == "zh":
                word = word.replace(" ", "")
            if len(word) < 1:
                continue
            if word not in seen:
                seen.add(word)
                out.append(word)
        return out

    def extract(self, text: str | List[str]) -> List[str] | List[List[str]]:
        if isinstance(text, list):
            snippets = [t.strip()[:self.max_chars] if t and t.strip() else ""
                        for t in text]
            try:
                all_ents = self.pipe(snippets)
            except Exception as exc:
                raise RuntimeError("batch NER inference failed") from exc
            return [self._process_ents(ents) for ents in all_ents]

        if not text or not text.strip():
            return []
        snippet = text.strip()[: self.max_chars]
        try:
            ents = self.pipe(snippet)
        except Exception as exc:
            raise RuntimeError("NER inference failed") from exc
        return self._process_ents(ents)

def jieba_tokenize(s: str):
    import jieba
    return [w for w in jieba.cut(s) if w.strip()]

class KeywordExtractor:
    def __init__(self, language: str, corpus: Optional[Sequence[str]] = None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.language = language
        self.vectorizer = None
        self.vocab = np.array([])
        self.fitted = False
        self.fit_scope = "none"

        if language == "zh":
            self._vectorizer_kwargs = dict(
                tokenizer=jieba_tokenize,
                token_pattern=None,
                ngram_range=(1, 1),
                min_df=1,
            )
        else:
            self._vectorizer_kwargs = dict(
                ngram_range=(1, 2),
                stop_words="english",
                min_df=1,
            )

        if corpus is not None:
            self.fit(corpus)

    def fit(self, corpus: Sequence[str]) -> "KeywordExtractor":
        from sklearn.feature_extraction.text import TfidfVectorizer

        texts = [c if (c and c.strip()) else " " for c in corpus]
        self.vectorizer = TfidfVectorizer(**self._vectorizer_kwargs)
        try:
            self.vectorizer.fit(texts)
            self.vocab = np.array(self.vectorizer.get_feature_names_out())
            self.fitted = True
        except ValueError:
            self.vectorizer = None
            self.fitted = False
            self.vocab = np.array([])
        return self

    def extract(self, text: str, topk: int) -> List[str]:
        if not self.fitted or self.vectorizer is None:
            return []
        if not text or not text.strip() or topk <= 0:
            return []
        vec = self.vectorizer.transform([text])
        if vec.nnz == 0:
            return []
        coo = vec.tocoo()
        pairs = sorted(zip(coo.col, coo.data), key=lambda x: x[1], reverse=True)
        return [str(self.vocab[idx]) for idx, _ in pairs[:topk]]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "language": self.language,
            "vectorizer": self.vectorizer,
            "vocab": self.vocab,
            "fitted": self.fitted,
            "fit_scope": self.fit_scope,
            "kwargs": {k: v for k, v in self._vectorizer_kwargs.items()
                       if k != "tokenizer"},
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path, language: Optional[str] = None) -> "KeywordExtractor":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"TF-IDF model not found: {path}")
        with open(path, "rb") as f:
            payload = pickle.load(f)
        lang = language or payload.get("language", "en")
        if lang != payload.get("language", lang):
            raise ValueError("TF-IDF language mismatch")
        obj = cls(lang, corpus=None)
        obj.vectorizer = payload.get("vectorizer")
        obj.vocab = payload.get("vocab", np.array([]))
        obj.fitted = bool(payload.get("fitted", obj.vectorizer is not None))
        obj.fit_scope = payload.get("fit_scope", "loaded")
        return obj

class SemanticUnitExtractor:
    def __init__(self, ner: NERExtractor, keyword: KeywordExtractor):
        self.ner = ner
        self.keyword = keyword

    @staticmethod
    def _dedup(items: Sequence[str]) -> List[str]:
        out, seen = [], set()
        for u in items:
            u = (u or "").strip()
            if u and u not in seen:
                seen.add(u)
                out.append(u)
        return out

    def complete(self, ner_units: Sequence[str], text: str,
                 max_units: int, tfidf_topk: int) -> List[str]:
        units = self._dedup(ner_units)[:max_units]
        if len(units) < max_units and tfidf_topk > 0:
            for k in self.keyword.extract(text, topk=tfidf_topk):
                if k not in units:
                    units.append(k)
                if len(units) >= max_units:
                    break
        return units[:max_units]

    def extract_detailed(self, text: str, max_units: int, tfidf_topk: int
                         ) -> Tuple[List[str], List[str]]:
        if not text or not text.strip() or max_units <= 0:
            return [], []
        ner_units = self._dedup(self.ner.extract(text) or [])
        return self.complete(ner_units, text, max_units, tfidf_topk), ner_units

    def extract(self, text: str | List[str], max_units: int, tfidf_topk: int
                ) -> List[str] | List[List[str]]:
        if isinstance(text, list):
            ner_results = self.ner.extract(text)
            return [self.complete(ner_units, t, max_units, tfidf_topk)
                    for t, ner_units in zip(text, ner_results)]
        return self.extract_detailed(text, max_units, tfidf_topk)[0]

    def extract_detailed_batch(self, texts: List[str], max_units: int,
                               tfidf_topk: int
                               ) -> Tuple[List[List[str]], List[List[str]]]:
        if not texts:
            return [], []
        ner_results = self.ner.extract(texts)
        units_all, ner_all = [], []
        for t, ner_units in zip(texts, ner_results):
            ner_units = self._dedup(ner_units or [])
            units_all.append(self.complete(ner_units, t, max_units, tfidf_topk))
            ner_all.append(ner_units)
        return units_all, ner_all


def fit_keyword_train_only(language: str, items: dict, cache_root,
                           logger=None) -> KeywordExtractor:
    import json
    from pathlib import Path

    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    tfidf_path = cache_root / "tfidf.joblib"

    if tfidf_path.exists():
        kw = KeywordExtractor.load(tfidf_path, language)
        if logger is not None:
            logger.info(f"reusing the existing TF-IDF: {tfidf_path}")
        return kw

    split_path = cache_root / "split.json"
    if split_path.exists():
        split_map = json.loads(split_path.read_text(encoding="utf-8"))
        corpus = [items[i].get("caption", "") or ""
                  for i, sp in split_map.items() if sp == "train" and i in items]
        scope = f"train split ({len(corpus)} samples)"
    else:
        raise FileNotFoundError("split.json is missing, fitting TF-IDF on all data is not allowed")

    kw = KeywordExtractor(language, corpus)
    kw.fit_scope = "train" if split_path.exists() else "all"
    if kw.fitted:
        kw.save(tfidf_path)
        if logger is not None:
            logger.info(f"TF-IDF fitted on {scope} -> {tfidf_path}")
    return kw


def get_ocr_tfidf_topk(fg) -> int:
    return int(fg.tfidf_topk) if bool(getattr(fg, "ocr_tfidf", False)) else 0
