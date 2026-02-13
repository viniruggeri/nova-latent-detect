"""
Embedding extraction using MobileNetV2.
"""

from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class EmbeddingExtractor:

    EMBEDDING_DIM = 1280

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        self.model.classifier = nn.Identity()
        self.model.eval()
        self.model.to(self.device)

        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((160, 160)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def extract(self, face_crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        embedding = self.model(tensor).squeeze().cpu().numpy()
        norm = np.linalg.norm(embedding)
        if norm > 1e-10:
            embedding /= norm
        return embedding

    @torch.no_grad()
    def extract_from_file(self, image_path) -> np.ndarray | None:
        try:
            from PIL import Image
            img = Image.open(image_path).convert("RGB")
            tensor = T.Compose([
                T.Resize((160, 160)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])(img).unsqueeze(0).to(self.device)
            embedding = self.model(tensor).squeeze().cpu().numpy()
            norm = np.linalg.norm(embedding)
            if norm > 1e-10:
                embedding /= norm
            return embedding
        except Exception as e:
            print(f"Erro ao processar {image_path}: {e}")
            return None


def build_reference_database(
    data_dir: str | Path = "reference_db/raw/train",
    output_dir: str | Path = "saved",
    max_per_class: int | None = None,
):

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    extractor = EmbeddingExtractor()

    embeddings = []
    labels = []
    clusters = {}

    for subdir in sorted(data_dir.iterdir()):
        if not subdir.is_dir():
            continue
        label = subdir.name.lower()
        clusters[label] = []
        print(f"Processando '{label}'...")

        img_paths = list(subdir.glob("*.jpg")) + list(subdir.glob("*.png"))
        if max_per_class is not None:
            img_paths = img_paths[:max_per_class]

        count = 0
        for img_path in img_paths:
            emb = extractor.extract_from_file(img_path)
            if emb is not None:
                embeddings.append(emb)
                labels.append(label)
                clusters[label].append(emb)
                count += 1
        print(f"  → {count} imagens processadas")

    if not embeddings:
        print(f"ERRO: Nenhuma imagem encontrada em {data_dir}")
        return

    embeddings_arr = np.stack(embeddings)

    centroids = {}
    for label, embs in clusters.items():
        if not embs:
            continue
        centroid = np.mean(np.stack(embs), axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 1e-10:
            centroid /= norm
        centroids[label] = centroid

    np.save(output_dir / "embeddings.npy", embeddings_arr)
    np.save(output_dir / "labels.npy", np.array(labels))
    np.save(output_dir / "centroids.npy", centroids, allow_pickle=True)

    print("\nPreprocessing complete!")
    print(f"  {len(embeddings_arr)} embeddings ({embeddings_arr.shape})")
    print(f"  {len(centroids)} classes: {list(centroids.keys())}")
    print(f"  Saved to {output_dir}/")


def build_cat_database(
    data_dir: str | Path = "reference_db/raw_cats/data/train/gato",
    output_dir: str | Path = "saved",
    max_images: int | None = None,
    skip_augmented: bool = True,
):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    extractor = EmbeddingExtractor()

    embeddings = []
    paths = []

    img_files = sorted(list(data_dir.rglob("*.jpg")) + list(data_dir.rglob("*.png")))

    if skip_augmented:
        img_files = [p for p in img_files if "_aug" not in p.stem]

    if max_images is not None:
        img_files = img_files[:max_images]

    total = len(img_files)
    print(f"Processing {total} cat images from '{data_dir}'...")

    for i, img_path in enumerate(img_files):
        emb = extractor.extract_from_file(img_path)
        if emb is not None:
            embeddings.append(emb)
            paths.append(str(img_path))
        if (i + 1) % 100 == 0 or (i + 1) == total:
            print(f"  [{i+1}/{total}] processadas")

    if not embeddings:
        print(f"ERRO: Nenhuma imagem encontrada em {data_dir}")
        return

    embeddings_arr = np.stack(embeddings)
    paths_arr = np.array(paths)

    np.save(output_dir / "cat_embeddings.npy", embeddings_arr)
    np.save(output_dir / "cat_paths.npy", paths_arr)

    print(f"\nCat database complete!")
    print(f"  {len(embeddings_arr)} cats indexed ({embeddings_arr.shape})")
    print(f"  Saved to {output_dir}/cat_embeddings.npy + cat_paths.npy")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Gera banco de embeddings de referencia")
    parser.add_argument("--data-dir", default="reference_db/raw/train",
                        help="Diretorio com subpastas de expressoes")
    parser.add_argument("--output-dir", default="saved",
                        help="Diretorio de saida para .npy")
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="Limite de imagens por classe (para teste rapido)")
    parser.add_argument("--cats", action="store_true",
                        help="Modo gato: indexa imagens de gato sem label")
    parser.add_argument("--cat-dir", default="reference_db/raw_cats/data/train/gato",
                        help="Diretorio de imagens de gato")
    parser.add_argument("--max-cats", type=int, default=None,
                        help="Limite de imagens de gato")
    args = parser.parse_args()

    if args.cats:
        build_cat_database(args.cat_dir, args.output_dir, args.max_cats)
    else:
        build_reference_database(args.data_dir, args.output_dir, args.max_per_class)
