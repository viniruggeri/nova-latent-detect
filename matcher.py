"""
Latent space matching with adaptive thresholding.
"""

from pathlib import Path
from collections import deque
import numpy as np
import cv2


class LatentMatcher:

    def __init__(
        self,
        centroids_path: str | Path = "saved/centroids.npy",
        embeddings_path: str | Path | None = "saved/embeddings.npy",
        labels_path: str | Path | None = "saved/labels.npy",
        adaptive_window: int = 60,
        adaptive_k: float = 1.5,
        base_threshold: float = 0.75,
    ):
        centroids_dict = np.load(centroids_path, allow_pickle=True).item()
        self.labels = list(centroids_dict.keys())
        self.centroids = np.stack([centroids_dict[lb] for lb in self.labels])

        self.all_embeddings = None
        self.all_labels = None
        if embeddings_path and Path(embeddings_path).exists():
            self.all_embeddings = np.load(embeddings_path)
        if labels_path and Path(labels_path).exists():
            self.all_labels = np.load(labels_path, allow_pickle=True)

        self.adaptive_window = adaptive_window
        self.adaptive_k = adaptive_k
        self.base_threshold = base_threshold
        self._score_history = deque(maxlen=adaptive_window)

    def match(self, embedding: np.ndarray) -> dict:
        scores = self.centroids @ embedding

        best_idx = int(np.argmax(scores))
        best_label = self.labels[best_idx]
        best_score = float(scores[best_idx])

        self._score_history.append(best_score)
        threshold = self._compute_adaptive_threshold()

        all_scores = {self.labels[i]: float(scores[i]) for i in range(len(self.labels))}

        return {
            "best_label": best_label,
            "best_score": best_score,
            "all_scores": all_scores,
            "threshold": threshold,
            "triggered": best_score > threshold,
            "scores_array": scores,
        }

    def _compute_adaptive_threshold(self) -> float:
        """
        Calcula threshold adaptativo: μ + k·σ da janela recente.

        Se a janela ainda não tem dados suficientes, usa base_threshold.
        O threshold nunca fica abaixo de base_threshold.
        """
        if len(self._score_history) < 10:
            return self.base_threshold

        arr = np.array(self._score_history)
        mu = arr.mean()
        sigma = arr.std()
        adaptive = mu + self.adaptive_k * sigma
        return max(adaptive, self.base_threshold)

    def compute_density(self, embedding: np.ndarray, k: int = 10) -> float:
        """
        Calcula a densidade local do embedding no espaço latente.

        Usa distância média aos K vizinhos mais próximos no banco de referência.
        Valor alto = embedding em região densa (comum). Valor baixo = raro.

        Args:
            embedding: Vetor (1280,) normalizado L2.
            k: Número de vizinhos para estimar densidade.

        Returns:
            Float entre 0-1 representando a densidade (1 = muito denso/comum).
        """
        if self.all_embeddings is None:
            return 0.0

        # Distâncias cosine para todos os embeddings do banco
        similarities = self.all_embeddings @ embedding
        # Top-K mais similares
        top_k = np.sort(similarities)[-k:]
        # Média das similaridades = proxy de densidade
        return float(np.mean(top_k))

    def get_reference_data(self) -> dict:
        """Retorna dados de referência para o dashboard."""
        return {
            "centroids": self.centroids,
            "centroid_labels": self.labels,
            "all_embeddings": self.all_embeddings,
            "all_labels": self.all_labels,
        }

    def save_snapshot(self, live_embeddings: np.ndarray, output_path: str | Path = "saved/snapshot.npz"):
        """
        Salva snapshot do espaço latente atual (referência + frames ao vivo).

        Args:
            live_embeddings: Array (N, 1280) dos embeddings recentes do live.
            output_path: Caminho de saída.
        """
        np.savez(
            output_path,
            ref_embeddings=self.all_embeddings,
            ref_labels=self.all_labels,
            centroids=self.centroids,
            centroid_labels=np.array(self.labels),
            live_embeddings=live_embeddings,
        )
        print(f"Snapshot salvo em {output_path}")


class CatMirrorMatcher:
    """
    Matcher 'espelho de gato': encontra o gato mais parecido com voce via KNN.

    Nao usa labels — pura proximidade no espaco latente.
    Dado seu embedding, retorna os K gatos mais proximos + suas imagens.
    """

    def __init__(
        self,
        cat_embeddings_path: str | Path = "saved/cat_embeddings.npy",
        cat_paths_path: str | Path = "saved/cat_paths.npy",
        human_centroids_path: str | Path | None = "saved/centroids.npy",
        human_embeddings_path: str | Path | None = "saved/embeddings.npy",
        human_labels_path: str | Path | None = "saved/labels.npy",
        top_k: int = 5,
        adaptive_window: int = 60,
        base_threshold: float = 0.65,
    ):
        """
        Args:
            cat_embeddings_path: Embeddings dos gatos (N, 1280).
            cat_paths_path: Caminhos das imagens dos gatos (N,).
            human_centroids_path: Centroides humanos (para saber SUA expressao).
            human_embeddings_path: Embeddings humanos (para dashboard).
            human_labels_path: Labels humanos (para dashboard).
            top_k: Quantos gatos mais proximos retornar.
            adaptive_window: Janela de historico para threshold.
            base_threshold: Threshold minimo de similaridade.
        """
        # Banco de gatos
        self.cat_embeddings = np.load(cat_embeddings_path)  # (N_cats, 1280)
        self.cat_paths = np.load(cat_paths_path, allow_pickle=True)  # (N_cats,)
        self.top_k = top_k

        # Banco humano (para classificar SUA expressao, opcional)
        self.human_centroids = None
        self.human_labels = None
        if human_centroids_path and Path(human_centroids_path).exists():
            centroids_dict = np.load(human_centroids_path, allow_pickle=True).item()
            self.human_labels = list(centroids_dict.keys())
            self.human_centroids = np.stack([centroids_dict[lb] for lb in self.human_labels])

        # Embeddings humanos para dashboard
        self.all_embeddings = None
        self.all_labels = None
        if human_embeddings_path and Path(human_embeddings_path).exists():
            self.all_embeddings = np.load(human_embeddings_path)
        if human_labels_path and Path(human_labels_path).exists():
            self.all_labels = np.load(human_labels_path, allow_pickle=True)

        # Threshold adaptativo
        self._score_history: deque = deque(maxlen=adaptive_window)
        self.base_threshold = base_threshold

        # Cache de imagens de gato ja carregadas (evita recarregar)
        self._img_cache: dict = {}

        print(f"[CAT-MIRROR] {len(self.cat_embeddings)} gatos indexados")
        if self.human_centroids is not None:
            print(f"[CAT-MIRROR] {len(self.human_labels)} expressoes humanas: {self.human_labels}")

    def match(self, embedding: np.ndarray) -> dict:
        """
        Encontra os gatos mais parecidos com o embedding atual.

        Tambem classifica sua expressao humana (se centroides disponiveis).

        Returns:
            dict com:
                'best_cat_score': similaridade com o gato mais proximo
                'best_cat_path': caminho da imagem do gato mais proximo
                'best_cat_img': imagem OpenCV do gato (ou None se nao carregada)
                'top_k_scores': top-K scores
                'top_k_paths': top-K caminhos
                'your_expression': sua expressao humana (se disponivel)
                'your_expression_score': score da sua expressao
                'all_scores': dict de scores por expressao humana
                'threshold': threshold adaptativo
                'triggered': se score > threshold
                'best_label': label unificado (para compatibilidade)
                'best_score': score unificado
                'scores_array': array de scores
        """
        # 1) Encontra gatos mais proximos (cosine = dot product p/ L2-normalizados)
        cat_similarities = self.cat_embeddings @ embedding  # (N_cats,)
        top_k_idx = np.argsort(cat_similarities)[-self.top_k:][::-1]

        best_idx = top_k_idx[0]
        best_cat_score = float(cat_similarities[best_idx])
        best_cat_path = str(self.cat_paths[best_idx])

        top_k_scores = [float(cat_similarities[i]) for i in top_k_idx]
        top_k_paths = [str(self.cat_paths[i]) for i in top_k_idx]

        # Carrega imagem do gato mais proximo (com cache)
        best_cat_img = self._load_cat_image(best_cat_path)

        # 2) Classifica SUA expressao humana
        your_expression = ""
        your_expression_score = 0.0
        all_scores = {}
        if self.human_centroids is not None:
            human_sims = self.human_centroids @ embedding
            best_human_idx = int(np.argmax(human_sims))
            your_expression = self.human_labels[best_human_idx]
            your_expression_score = float(human_sims[best_human_idx])
            all_scores = {self.human_labels[i]: float(human_sims[i])
                          for i in range(len(self.human_labels))}

        # 3) Threshold adaptativo
        self._score_history.append(best_cat_score)
        threshold = self._compute_threshold()

        # Monta label unificado: "sua_expressao -> gato"
        best_label = your_expression if your_expression else "cat-match"

        return {
            # Resultado do gato
            "best_cat_score": best_cat_score,
            "best_cat_path": best_cat_path,
            "best_cat_img": best_cat_img,
            "top_k_scores": top_k_scores,
            "top_k_paths": top_k_paths,
            # Sua expressao
            "your_expression": your_expression,
            "your_expression_score": your_expression_score,
            # Compatibilidade com pipeline existente
            "best_label": best_label,
            "best_score": best_cat_score,
            "all_scores": all_scores if all_scores else {"cat": best_cat_score},
            "threshold": threshold,
            "triggered": best_cat_score > threshold,
            "scores_array": cat_similarities[top_k_idx],
        }

    def _compute_threshold(self) -> float:
        if len(self._score_history) < 10:
            return self.base_threshold
        arr = np.array(self._score_history)
        return max(float(arr.mean() + 1.0 * arr.std()), self.base_threshold)

    def _load_cat_image(self, path: str, size: int = 160) -> np.ndarray | None:
        """Carrega e cacheia imagem de gato."""
        if path in self._img_cache:
            return self._img_cache[path]
        img = cv2.imread(path)
        if img is not None:
            img = cv2.resize(img, (size, size))
            # Cache limitado a 50 imagens
            if len(self._img_cache) > 50:
                self._img_cache.pop(next(iter(self._img_cache)))
            self._img_cache[path] = img
        return img

    def compute_density(self, embedding: np.ndarray, k: int = 10) -> float:
        """Densidade local no banco de gatos."""
        similarities = self.cat_embeddings @ embedding
        top_k = np.sort(similarities)[-k:]
        return float(np.mean(top_k))

    def get_reference_data(self) -> dict:
        """Retorna dados para o dashboard."""
        return {
            "centroids": self.human_centroids if self.human_centroids is not None else np.empty((0, 1280)),
            "centroid_labels": self.human_labels if self.human_labels else [],
            "all_embeddings": self.cat_embeddings,  # mostra gatos no PCA
            "all_labels": np.array(["cat"] * len(self.cat_embeddings)),
        }

    def save_snapshot(self, live_embeddings: np.ndarray, output_path: str | Path = "saved/snapshot.npz"):
        np.savez(
            output_path,
            cat_embeddings=self.cat_embeddings,
            cat_paths=self.cat_paths,
            live_embeddings=live_embeddings,
        )
        print(f"Snapshot salvo em {output_path}")
