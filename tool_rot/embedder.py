"""
tool_rot/embedder.py
Local embedding using ONNX Runtime + MiniLM-L6-v2.
No torch, no internet calls during routing. Model downloaded once on first use.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger("tool-rot.embedder")

_ONNX_URL = (
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"
    "/resolve/main/onnx/model.onnx"
)
_TOKENIZER_URL = (
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"
    "/resolve/main/tokenizer.json"
)

EMBED_DIM = 384


class Embedder:
    """
    Wraps ONNX Runtime MiniLM-L6-v2 for local sentence embeddings.
    Falls back to TF-IDF if ONNX model is unavailable.
    """

    def __init__(self, cache_dir: Path, model_name: str = "all-MiniLM-L6-v2"):
        self.cache_dir = cache_dir
        self.model_name = model_name
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session = None
        self._tokenizer = None
        self._tfidf_fallback = None
        self._tfidf_fitted = False
        self._mode = "uninit"

    def setup(self) -> str:
        """Download model if needed, initialise session. Returns mode string."""
        if self.model_name.lower() in {"tfidf", "sklearn-tfidf"}:
            self._setup_tfidf()
            self._mode = "tfidf"
            return "tfidf"
        if self.model_name not in {"all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"}:
            raise ValueError(f"Unsupported embedder: {self.model_name}")
        try:
            self._setup_onnx()
            self._mode = "onnx"
            logger.info("Embedder: ONNX MiniLM-L6-v2 ready")
            return "onnx"
        except Exception as e:
            logger.warning(f"ONNX embedder failed ({e}), falling back to TF-IDF")
            self._setup_tfidf()
            self._mode = "tfidf"
            return "tfidf"

    def _setup_onnx(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_path = self.cache_dir / "minilm.onnx"
        tokenizer_path = self.cache_dir / "tokenizer.json"

        if not model_path.exists():
            logger.info("Downloading MiniLM-L6-v2 ONNX model (~23 MB)…")
            self._download(_ONNX_URL, model_path)

        if not tokenizer_path.exists():
            logger.info("Downloading tokenizer…")
            self._download(_TOKENIZER_URL, tokenizer_path)

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=128)
        self._tokenizer.enable_truncation(max_length=128)

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        opts.log_severity_level = 3
        self._session = ort.InferenceSession(str(model_path), opts)

    def _download(self, url: str, dest: Path):
        import httpx

        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(chunk_size=65536):
                    f.write(chunk)

    def _encode_onnx(self, texts: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        token_type_ids = np.zeros_like(input_ids)

        outputs = self._session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            },
        )
        token_embeddings = outputs[0]
        mask = attention_mask[:, :, np.newaxis]
        sum_embeddings = np.sum(token_embeddings * mask, axis=1)
        sum_mask = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        embeddings = sum_embeddings / sum_mask
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return (embeddings / np.clip(norms, 1e-9, None)).astype(np.float32)

    def _setup_tfidf(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
        self._svd = None
        self._tfidf_corpus: list[str] = []
        self._tfidf_fitted = False

    def _fit_tfidf(self, corpus: list[str]):
        from sklearn.decomposition import TruncatedSVD

        self._tfidf_corpus = list(corpus)
        tfidf_matrix = self._tfidf.fit_transform(corpus)
        n_components = min(EMBED_DIM, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
        n_components = max(n_components, 1)
        self._svd_dim = n_components
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        self._svd.fit(tfidf_matrix)
        self._tfidf_fitted = True

    def _encode_tfidf(self, texts: list[str]) -> np.ndarray:
        tfidf_matrix = self._tfidf.transform(texts)
        reduced = self._svd.transform(tfidf_matrix).astype(np.float32)
        if reduced.shape[1] < EMBED_DIM:
            pad = np.zeros((reduced.shape[0], EMBED_DIM - reduced.shape[1]), dtype=np.float32)
            reduced = np.concatenate([reduced, pad], axis=1)
        norms = np.linalg.norm(reduced, axis=1, keepdims=True)
        return reduced / np.clip(norms, 1e-9, None)

    def fit(self, corpus: list[str]):
        """Fit on the full tool corpus. Required before encode() in TF-IDF mode."""
        if self._mode == "tfidf":
            self._fit_tfidf(corpus)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of strings → (N, 384) float32 array."""
        if not texts:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        if self._mode == "onnx":
            return self._encode_onnx(texts)
        elif self._mode == "tfidf":
            if not self._tfidf_fitted:
                self._fit_tfidf(texts)
            return self._encode_tfidf(texts)
        else:
            raise RuntimeError("Embedder not initialised. Call setup() first.")

    def encode_one(self, text: str) -> np.ndarray:
        """Encode a single string → (384,) float32 array."""
        return self.encode([text])[0]
