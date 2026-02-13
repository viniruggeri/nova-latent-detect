"""
Main pipeline: Webcam -> Detection -> Embedding -> Matching -> Overlay.
"""

import argparse
import time
from pathlib import Path
import cv2
import numpy as np

from video_capture import VideoCapture
from face_detector import FaceDetector
from embedding_extractor import EmbeddingExtractor
from matcher import LatentMatcher, CatMirrorMatcher
from temporal_smoothing import TemporalSmoother


SAVED_DIR = Path("saved")
DASHBOARD_STATE_PATH = SAVED_DIR / "dashboard_state.npz"
REFERENCE_IMG_DIR = Path("reference_db")
EXPRESSION_IMAGES = {}


def load_expression_images():
    for subdir in REFERENCE_IMG_DIR.iterdir():
        if not subdir.is_dir() or subdir.name == "raw":
            continue
        # Pega primeira imagem da pasta
        imgs = list(subdir.glob("*.jpg")) + list(subdir.glob("*.png"))
        if imgs:
            img = cv2.imread(str(imgs[0]))
            if img is not None:
                img = cv2.resize(img, (120, 120))
                EXPRESSION_IMAGES[subdir.name.lower()] = img


def draw_overlay(frame, result, smoother, density, face_bbox=None):
    h, w = frame.shape[:2]

    # Bounding box do rosto
    if face_bbox is not None:
        x, y, bw, bh = face_bbox
        color = (0, 255, 0) if result["triggered"] else (200, 200, 200)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (320, 200), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    label = result["best_label"].upper()
    score = result["best_score"]
    threshold = result["threshold"]
    triggered = result["triggered"]
    stats = smoother.get_score_stats()
    stability = smoother.get_stability()

    color_text = (0, 255, 100) if triggered else (200, 200, 200)

    cv2.putText(frame, f"Expressao: {label}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_text, 2)
    cv2.putText(frame, f"Score: {score:.4f}", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"Threshold: {threshold:.4f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 255), 1)
    cv2.putText(frame, f"Estabilidade: {stability:.1%}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
    cv2.putText(frame, f"Densidade: {density:.4f}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 255), 1)
    cv2.putText(frame, f"Media: {stats['mean']:.3f} | Std: {stats['std']:.3f}", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    bar_y = 160
    bar_w = 280
    cv2.rectangle(frame, (20, bar_y), (20 + bar_w, bar_y + 15), (50, 50, 50), -1)
    fill_w = int(bar_w * min(score, 1.0))
    bar_color = (0, 255, 100) if triggered else (100, 200, 255)
    cv2.rectangle(frame, (20, bar_y), (20 + fill_w, bar_y + 15), bar_color, -1)
    # Marcador de threshold
    th_x = 20 + int(bar_w * min(threshold, 1.0))
    cv2.line(frame, (th_x, bar_y - 3), (th_x, bar_y + 18), (0, 0, 255), 2)

    # Imagem de referência quando triggered
    if triggered and result["best_label"] in EXPRESSION_IMAGES:
        ref_img = EXPRESSION_IMAGES[result["best_label"]]
        rh, rw = ref_img.shape[:2]
        x_pos = w - rw - 10
        y_pos = 10
        if y_pos + rh <= h and x_pos >= 0:
            frame[y_pos:y_pos + rh, x_pos:x_pos + rw] = ref_img
            cv2.putText(frame, f"DETECTADO: {label}", (x_pos, y_pos + rh + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Top-3 scores (canto inferior esquerdo)
    sorted_scores = sorted(result["all_scores"].items(), key=lambda x: -x[1])[:3]
    y_off = h - 80
    for i, (lbl, sc) in enumerate(sorted_scores):
        cv2.putText(frame, f"{lbl}: {sc:.3f}", (20, y_off + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    return frame


def draw_cat_overlay(frame, result, smoother, density, face_bbox=None):
    """
    Overlay para modo espelho de gato.

    Mostra: sua expressao, o gato mais parecido, scores, top-K mini gatos.
    """
    h, w = frame.shape[:2]

    # Bounding box do rosto
    if face_bbox is not None:
        x, y, bw, bh = face_bbox
        color = (0, 255, 0) if result["triggered"] else (200, 200, 200)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)

    # Painel info (fundo semi-transparente)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (340, 220), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cat_score = result["best_cat_score"]
    your_expr = result.get("your_expression", "")
    your_score = result.get("your_expression_score", 0.0)
    threshold = result["threshold"]
    triggered = result["triggered"]
    stability = smoother.get_stability()

    # Sua expressao
    color_text = (0, 255, 100) if triggered else (200, 200, 200)
    if your_expr:
        cv2.putText(frame, f"Voce: {your_expr.upper()} ({your_score:.3f})", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 100), 2)
    cv2.putText(frame, f"Cat match: {cat_score:.4f}", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_text, 2)
    cv2.putText(frame, f"Threshold: {threshold:.4f}", (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 255), 1)
    cv2.putText(frame, f"Estabilidade: {stability:.1%}", (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 100), 1)
    cv2.putText(frame, f"Densidade: {density:.4f}", (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 255), 1)

    # Barra de similaridade cat
    bar_y = 140
    bar_w = 300
    cv2.rectangle(frame, (20, bar_y), (20 + bar_w, bar_y + 15), (50, 50, 50), -1)
    fill_w = int(bar_w * min(cat_score, 1.0))
    bar_color = (0, 255, 100) if triggered else (100, 200, 255)
    cv2.rectangle(frame, (20, bar_y), (20 + fill_w, bar_y + 15), bar_color, -1)
    th_x = 20 + int(bar_w * min(threshold, 1.0))
    cv2.line(frame, (th_x, bar_y - 3), (th_x, bar_y + 18), (0, 0, 255), 2)

    # Imagem do gato mais parecido (grande, canto superior direito)
    cat_img = result.get("best_cat_img")
    if cat_img is not None:
        rh, rw = cat_img.shape[:2]
        x_pos = w - rw - 10
        y_pos = 10
        # Borda colorida
        border_color = (0, 255, 0) if triggered else (150, 150, 150)
        cv2.rectangle(frame, (x_pos - 3, y_pos - 3),
                      (x_pos + rw + 3, y_pos + rh + 3), border_color, 3)
        if y_pos + rh <= h and x_pos >= 0:
            frame[y_pos:y_pos + rh, x_pos:x_pos + rw] = cat_img

        label_text = "SEU GATO" if triggered else "Gato mais proximo"
        cv2.putText(frame, label_text, (x_pos, y_pos + rh + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, border_color, 2)

    # Top-K mini gatos (barra inferior)
    top_k_scores = result.get("top_k_scores", [])
    top_k_paths = result.get("top_k_paths", [])
    mini_size = 64
    y_mini = h - mini_size - 30
    for i, (sc, path) in enumerate(zip(top_k_scores[:5], top_k_paths[:5])):
        x_mini = 10 + i * (mini_size + 8)
        if x_mini + mini_size > w:
            break
        mini_img = cv2.imread(path)
        if mini_img is not None:
            mini_img = cv2.resize(mini_img, (mini_size, mini_size))
            if y_mini + mini_size <= h:
                frame[y_mini:y_mini + mini_size, x_mini:x_mini + mini_size] = mini_img
                cv2.putText(frame, f"{sc:.2f}", (x_mini, y_mini - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    # Top-3 expressoes humanas
    all_scores = result.get("all_scores", {})
    if all_scores and "cat" not in all_scores:
        sorted_scores = sorted(all_scores.items(), key=lambda x: -x[1])[:3]
        y_off = 170
        for i, (lbl, sc) in enumerate(sorted_scores):
            cv2.putText(frame, f"{lbl}: {sc:.3f}", (20, y_off + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    return frame


def write_dashboard_state(matcher, smoother, result, density):
    """Escreve estado compartilhado para o dashboard Streamlit ler."""
    ref_data = matcher.get_reference_data()
    temporal = smoother.get_temporal_data()
    live_embs = smoother.recent_embeddings

    np.savez(
        DASHBOARD_STATE_PATH,
        # Dados de referência
        ref_embeddings=ref_data["all_embeddings"] if ref_data["all_embeddings"] is not None else np.empty((0, 1280)),
        ref_labels=ref_data["all_labels"] if ref_data["all_labels"] is not None else np.array([]),
        centroids=ref_data["centroids"],
        centroid_labels=np.array(ref_data["centroid_labels"]),
        # Dados ao vivo
        live_embeddings=live_embs,
        frames=np.array(temporal["frames"]),
        scores=np.array(temporal["scores"]),
        labels=np.array(temporal["labels"]),
        # Resultado atual
        threshold=np.array(result["threshold"]),
        triggered=np.array(result["triggered"]),
        best_label=np.array(result["best_label"]),
        best_score=np.array(result["best_score"]),
        all_scores=np.array(result["all_scores"]),
        # Métricas
        stability=np.array(temporal["stability"]),
        density=np.array(density),
    )


def run_pipeline(args):
    print("Nova Latent Rec - Real-time Recognition Pipeline")
    print("=" * 50)

    # Verifica banco de referencia
    centroids_path = SAVED_DIR / "centroids.npy"
    cat_embeddings_path = SAVED_DIR / "cat_embeddings.npy"
    cat_mode = args.cat_mode

    if cat_mode:
        if not cat_embeddings_path.exists():
            print("[WARN] Cat database not found!")
            print("  Run: python embedding_extractor.py --cats --max-cats 200")
            return
    else:
        if not centroids_path.exists():
            print("[WARN] Reference database not found!")
            print("  Run: python embedding_extractor.py")
            return
            return

    print("\n[VIDEO] Starting webcam...")
    cap = VideoCapture(source=0, width=640, height=480).start()

    print("[FACE] Loading face detector...")
    detector = FaceDetector(min_confidence=0.5)

    print("[MODEL] Loading embedding model...")
    extractor = EmbeddingExtractor(device="cpu")

    print("[MATCHER] Loading reference database...")
    if cat_mode:
        matcher = CatMirrorMatcher(
            cat_embeddings_path=str(cat_embeddings_path),
            cat_paths_path=str(SAVED_DIR / "cat_paths.npy"),
            human_centroids_path=str(centroids_path) if centroids_path.exists() else None,
            human_embeddings_path=str(SAVED_DIR / "embeddings.npy"),
            human_labels_path=str(SAVED_DIR / "labels.npy"),
            base_threshold=args.base_threshold,
        )
        print("[MODE] Cat mirror mode enabled!")
    else:
        matcher = LatentMatcher(
            centroids_path=str(centroids_path),
            embeddings_path=str(SAVED_DIR / "embeddings.npy"),
            labels_path=str(SAVED_DIR / "labels.npy"),
            adaptive_window=args.adaptive_window,
            adaptive_k=args.adaptive_k,
            base_threshold=args.base_threshold,
        )

    smoother = TemporalSmoother(
        embedding_dim=1280,
        buffer_size=args.buffer_size,
        ema_alpha=args.ema_alpha,
        score_window=args.score_window,
    )

    print("[IMAGES] Loading reference images...")
    load_expression_images()
    print(f"   -> {len(EXPRESSION_IMAGES)} expressions loaded")

    print("\n[OK] Pipeline ready! Press 'q' to quit, 's' for snapshot.")
    print(f"   Skip: {args.skip_frames} | EMA: {args.ema_alpha}")
    if not args.no_dashboard:
        print("   Dashboard: streamlit run dashboard.py")
    print()

    frame_count = 0
    last_result = None
    last_density = 0.0
    fps_counter = 0
    fps_time = time.perf_counter()
    display_fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            frame_count += 1

            fps_counter += 1
            now = time.perf_counter()
            if now - fps_time >= 1.0:
                display_fps = fps_counter / (now - fps_time)
                fps_counter = 0
                fps_time = now

            process_this_frame = (frame_count % args.skip_frames == 0)

            if process_this_frame:
                face = detector.detect_largest(frame)

                if face is not None:
                    crop = face["crop"]
                    bbox = face["bbox"]

                    embedding = extractor.extract(crop)

                    smoothed = smoother.update(embedding)

                    result = matcher.match(smoothed)
                    result["all_scores"] = matcher.match(smoothed)["all_scores"]

                    density = matcher.compute_density(smoothed, k=10)

                    smoother.update(embedding, result["best_score"], result["best_label"])

                    last_result = result
                    last_density = density

                    # Escreve estado para dashboard (a cada N frames para não sobrecarregar IO)
                    if not args.no_dashboard and frame_count % (args.skip_frames * 3) == 0:
                        write_dashboard_state(matcher, smoother, result, density)

            # Desenha overlay com ultimo resultado disponivel
            if last_result is not None:
                face = detector.detect_largest(frame)
                bbox = face["bbox"] if face else None
                if cat_mode:
                    frame = draw_cat_overlay(frame, last_result, smoother, last_density, bbox)
                else:
                    frame = draw_overlay(frame, last_result, smoother, last_density, bbox)

            cv2.putText(frame, f"FPS: {display_fps:.1f}", (frame.shape[1] - 130, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            window_title = "Nova Latent Rec - Cat Mirror" if cat_mode else "Nova Latent Rec"
            cv2.imshow(window_title, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                live_embs = smoother.recent_embeddings
                snapshot_path = SAVED_DIR / f"snapshot_{int(time.time())}.npz"
                matcher.save_snapshot(live_embs, snapshot_path)
                print(f"[SNAPSHOT] Salvo: {snapshot_path}")
            elif key == ord("r"):
                smoother.reset()
                print("[RESET] Buffer temporal resetado")

    except KeyboardInterrupt:
        print("\n[STOP] Interrupted by user.")

    finally:
        if last_result is not None and not args.no_dashboard:
            write_dashboard_state(matcher, smoother, last_result, last_density)

        cap.stop()
        detector.close()
        cv2.destroyAllWindows()
        print("Pipeline stopped.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Nova Latent Rec - Real-time facial recognition via latent space"
    )
    parser.add_argument("--skip-frames", type=int, default=2,
                        help="Processar 1 a cada N frames (default: 2)")
    parser.add_argument("--buffer-size", type=int, default=100,
                        help="Tamanho do buffer de embeddings (default: 100)")
    parser.add_argument("--ema-alpha", type=float, default=0.3,
                        help="Fator EMA de suavização (0-1, default: 0.3)")
    parser.add_argument("--score-window", type=int, default=30,
                        help="Janela de scores para métricas (default: 30)")
    parser.add_argument("--adaptive-window", type=int, default=60,
                        help="Janela para threshold adaptativo (default: 60)")
    parser.add_argument("--adaptive-k", type=float, default=1.5,
                        help="Fator k de desvio padrão no threshold (default: 1.5)")
    parser.add_argument("--base-threshold", type=float, default=0.75,
                        help="Threshold mínimo fixo (default: 0.75)")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="Desabilita escrita de estado para dashboard")
    parser.add_argument("--cat-mode", action="store_true",
                        help="Modo espelho de gato: encontra o gato que mais parece com voce")
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())