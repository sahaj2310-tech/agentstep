"""AgentStep -- predict which action a coding agent takes next.

    >>> from agentstep import AgentStep
    >>> model = AgentStep()
    >>> model.predict({"current_prompt": "the auth tests are failing, take a look"})
    'run_tests'

The encoder is loaded lazily on the first prediction and then reused, so build one
AgentStep and keep it: construction is free, the first `predict()` pays the model
load, and everything after that is fast.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .serialize import ALL_ACTIONS, DEFAULT_SCHEME, serialize

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_DIR = os.environ.get("AGENTSTEP_MODEL_DIR",
                                   os.path.join(_PKG_ROOT, "models"))

DEFAULT_BATCH_SIZE = 64


class ModelNotFound(FileNotFoundError):
    """Raised when the encoder weights are missing from the model directory."""


class Prediction:
    """One prediction: the winning action plus the full probability distribution.

    Compares and prints as the action string, so it can be used directly where a
    plain label is expected::

        p = model.predict_proba(session)
        p.action          -> 'edit_file'
        p.confidence      -> 0.72
        p.top(3)          -> [('edit_file', 0.72), ('apply_patch', 0.18), ...]
        p['run_tests']    -> 0.01
    """

    __slots__ = ("action", "confidence", "probabilities")

    def __init__(self, probabilities: Dict[str, float]):
        self.probabilities = probabilities
        self.action, self.confidence = max(probabilities.items(), key=lambda kv: kv[1])

    def top(self, n: int = 3) -> List[Tuple[str, float]]:
        """The `n` most likely actions as `(action, probability)`, highest first."""
        return sorted(self.probabilities.items(), key=lambda kv: -kv[1])[:n]

    def __getitem__(self, action: str) -> float:
        return self.probabilities[action]

    def __eq__(self, other: Any) -> bool:
        return self.action == other if isinstance(other, str) else NotImplemented

    def __hash__(self) -> int:
        return hash(self.action)

    def __str__(self) -> str:
        return self.action

    def __repr__(self) -> str:
        return "Prediction(%r, confidence=%.3f)" % (self.action, self.confidence)

    def to_dict(self) -> Dict[str, Any]:
        # Copy: callers mutate the result (adding an id, rounding for display)
        # and must not corrupt this Prediction by doing so.
        return {"action": self.action,
                "confidence": self.confidence,
                "probabilities": dict(self.probabilities)}


class AgentStep:
    """Predicts the next action of a coding agent from a session snapshot.

    Args:
        model_dir: directory holding `encoder/` and `model_config.json`.
            Defaults to `models/` beside the package, or `$AGENTSTEP_MODEL_DIR`.
        device: `"cuda"`, `"cpu"`, or None to pick automatically.
        batch_size: snapshots per forward pass in the batch methods.
        max_length: token cap; defaults to the value the model was trained with.
    """

    def __init__(self,
                 model_dir: Optional[str] = None,
                 device: Optional[str] = None,
                 batch_size: int = DEFAULT_BATCH_SIZE,
                 max_length: Optional[int] = None):
        self.model_dir = os.path.abspath(model_dir or DEFAULT_MODEL_DIR)
        self.encoder_dir = os.path.join(self.model_dir, "encoder")
        self.batch_size = batch_size
        self._device = device
        self._max_length = max_length

        self.actions: List[str] = list(ALL_ACTIONS)
        self.config = self._read_config()
        order = self.config.get("label_order")
        if order and list(order) != self.actions:
            raise ValueError(
                "model_config.json label_order does not match serialize.ALL_ACTIONS; "
                "the model head and the action names are out of sync."
            )

        # The scheme travels with the model. Using a different one silently feeds
        # the encoder a shape it was never trained on, so it is read here and
        # never from the environment.
        self.scheme: str = self.config.get("serialization", DEFAULT_SCHEME)

        # Populated on first use.
        self._tokenizer = None
        self._model = None
        self._remap = None
        self._torch = None

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def _read_config(self) -> Dict[str, Any]:
        path = os.path.join(self.model_dir, "model_config.json")
        if not os.path.exists(path):
            return {}
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    @property
    def weights_path(self) -> str:
        return os.path.join(self.encoder_dir, "model.safetensors")

    @property
    def has_weights(self) -> bool:
        """Whether the checkpoint is on disk. Cheap -- does not load anything."""
        return os.path.exists(self.weights_path)

    def check_ready(self) -> None:
        """Raise ModelNotFound now rather than on the first prediction.

        Lets a caller fail fast with a clear message instead of surfacing a
        traceback from deep inside a batch.
        """
        if not self.has_weights:
            raise ModelNotFound(
                "No encoder weights at {}\n"
                "AgentStep needs the fine-tuned model files in {}. "
                "See the README section 'Getting the model weights'."
                .format(self.weights_path, self.encoder_dir)
            )

    @property
    def is_loaded(self) -> bool:
        """True once the encoder weights are in memory."""
        return self._model is not None

    @property
    def device(self) -> str:
        self._load()
        return self._device

    def _load(self) -> None:
        """Load tokenizer + weights. Idempotent; called automatically."""
        if self._model is not None:
            return

        self.check_ready()

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "AgentStep needs torch and transformers: "
                "pip install torch transformers sentencepiece"
            ) from e

        # Never reach for the network -- everything loads from local paths.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        if self._max_length is None:
            cfg_path = os.path.join(self.encoder_dir, "infer_config.json")
            self._max_length = 384
            if os.path.exists(cfg_path):
                with open(cfg_path, encoding="utf-8") as f:
                    self._max_length = int(json.load(f).get("max_length", 384))

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.encoder_dir)
        model = AutoModelForSequenceClassification.from_pretrained(self.encoder_dir)

        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(self._device)
        if self._device.startswith("cuda"):
            model.half()          # fp16 is what the checkpoint was saved in
        model.eval()
        self._model = model

        self._remap = self._load_vocab_remap()

    def _load_vocab_remap(self) -> Optional[np.ndarray]:
        """Build the old->new token id table for the pruned embedding matrix.

        The checkpoint's embedding matrix was cut down to only the tokens this
        data actually produces (~250k -> ~8.6k rows), but the tokenizer was left
        whole. So every id the tokenizer emits must be translated before it
        reaches the model; ids the pruned table has no row for map to <unk>.
        """
        path = os.path.join(self.encoder_dir, "vocab_remap.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        old2new = {int(k): v for k, v in raw["old2new"].items()}
        unk = int(raw["unk"])
        size = max(len(self._tokenizer), max(old2new) + 1)
        table = np.full(size, unk, dtype=np.int64)
        for old, new in old2new.items():
            table[old] = new
        return table

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict(self, session: Dict[str, Any]) -> str:
        """The single most likely next action for one snapshot."""
        return self.predict_proba(session).action

    def predict_proba(self, session: Dict[str, Any]) -> Prediction:
        """Full probability distribution over all 14 actions for one snapshot."""
        return self.predict_proba_batch([session])[0]

    def predict_batch(self, sessions: Sequence[Dict[str, Any]]) -> List[str]:
        """Most likely action for each snapshot. Far faster than looping."""
        return [p.action for p in self.predict_proba_batch(sessions)]

    def predict_proba_batch(self,
                            sessions: Sequence[Dict[str, Any]],
                            progress: bool = False) -> List[Prediction]:
        """Distributions for many snapshots, batched.

        Args:
            sessions: snapshot dicts. Missing fields are tolerated -- an empty
                dict is valid input and predicts from priors alone.
            progress: print a progress line per batch to stderr.
        """
        sessions = list(sessions)
        if not sessions:
            return []
        matrix = self._forward([serialize(s, self.scheme) for s in sessions],
                               progress=progress)
        return [Prediction(dict(zip(self.actions, row.tolist()))) for row in matrix]

    def _forward(self, texts: List[str], progress: bool = False) -> np.ndarray:
        """Serialized texts -> (N, 14) probability matrix."""
        self._load()
        torch = self._torch

        # Group similar lengths together so padding waste stays low, then undo
        # the reordering so results line up with the caller's input.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), len(self.actions)), dtype=np.float32)

        n_batches = (len(order) + self.batch_size - 1) // self.batch_size
        with torch.inference_mode():
            for b, start in enumerate(range(0, len(order), self.batch_size), 1):
                idx = order[start:start + self.batch_size]
                enc = self._tokenizer([texts[i] for i in idx],
                                      truncation=True,
                                      max_length=self._max_length,
                                      padding=True,
                                      return_tensors="pt").to(self._device)
                if self._remap is not None:
                    ids = enc["input_ids"].cpu().numpy()
                    enc["input_ids"] = torch.tensor(self._remap[ids],
                                                    device=self._device)
                logits = self._model(**enc).logits.float()
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                for j, i in enumerate(idx):
                    out[i] = probs[j]
                if progress:
                    print("\r  batch %d/%d" % (b, n_batches), end="", file=sys.stderr)
        if progress:
            print(file=sys.stderr)
        return out

    # ------------------------------------------------------------------ #
    def explain(self, session: Dict[str, Any]) -> str:
        """The exact text the encoder sees for this snapshot.

        Useful when a prediction looks wrong -- usually the snapshot is missing a
        field, and the serialized text shows it immediately.
        """
        return serialize(session, self.scheme)

    def __repr__(self) -> str:
        state = "loaded" if self.is_loaded else "not loaded"
        return "AgentStep(model_dir=%r, %s)" % (self.model_dir, state)
