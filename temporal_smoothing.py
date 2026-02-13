"""
Temporal smoothing for embeddings and scores.
"""

from collections import deque
import numpy as np


class TemporalSmoother:

    def __init__(
        self,
        embedding_dim: int = 1280,
        buffer_size: int = 100,
        ema_alpha: float = 0.3,
        score_window: int = 30,
    ):
        self.embedding_dim = embedding_dim
        self.ema_alpha = ema_alpha

        self.embedding_buffer = deque(maxlen=buffer_size)
        self._ema_embedding: np.ndarray | None = None

        self._score_buffer = deque(maxlen=score_window)
        self._label_buffer = deque(maxlen=score_window)
        self._time_buffer = deque(maxlen=score_window)

        self._frame_count = 0

    def update(self, embedding: np.ndarray, score: float = 0.0, label: str = "") -> np.ndarray:
        self._frame_count += 1

        self.embedding_buffer.append(embedding.copy())

        if self._ema_embedding is None:
            self._ema_embedding = embedding.copy()
        else:
            self._ema_embedding = (
                self.ema_alpha * embedding
                + (1.0 - self.ema_alpha) * self._ema_embedding
            )
            norm = np.linalg.norm(self._ema_embedding)
            if norm > 1e-10:
                self._ema_embedding /= norm

        # Armazena score & label
        self._score_buffer.append(score)
        self._label_buffer.append(label)
        self._time_buffer.append(self._frame_count)

        return self._ema_embedding.copy()

    @property
    def smoothed_embedding(self) -> np.ndarray | None:
        """Embedding suavizado mais recente."""
        return self._ema_embedding.copy() if self._ema_embedding is not None else None

    @property
    def recent_embeddings(self) -> np.ndarray:
        """Array (N, 1280) dos embeddings brutos no buffer."""
        if not self.embedding_buffer:
            return np.empty((0, self.embedding_dim))
        return np.stack(list(self.embedding_buffer))

    def get_stability(self) -> float:
        """
        Métrica de estabilidade: 1 - variância normalizada dos scores recentes.

        Retorna valor entre 0 (instável) e 1 (estável).
        """
        if len(self._score_buffer) < 5:
            return 0.0
        scores = np.array(self._score_buffer)
        variance = np.var(scores)
        # Normaliza: variância máxima teórica para scores [0,1] é 0.25
        stability = 1.0 - min(variance / 0.25, 1.0)
        return float(stability)

    def get_temporal_data(self) -> dict:
        """
        Retorna dados temporais para o dashboard.

        Returns:
            dict com 'frames', 'scores', 'labels', 'stability'.
        """
        return {
            "frames": list(self._time_buffer),
            "scores": list(self._score_buffer),
            "labels": list(self._label_buffer),
            "stability": self.get_stability(),
        }

    def get_score_stats(self) -> dict:
        """Estatísticas recentes dos scores."""
        if len(self._score_buffer) < 2:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        scores = np.array(self._score_buffer)
        return {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "min": float(scores.min()),
            "max": float(scores.max()),
        }

    def reset(self):
        """Reseta todos os buffers."""
        self.embedding_buffer.clear()
        self._ema_embedding = None
        self._score_buffer.clear()
        self._label_buffer.clear()
        self._time_buffer.clear()
        self._frame_count = 0
