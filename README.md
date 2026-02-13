# Nova Latent Rec

**Real-time recognition via latent space** — pure matching, no hardcoded classification.

Works with any labeled dataset (human or not) as long as images are organized in subfolders by class.

---

## Architecture

```
Webcam (thread)
  │
  ▼
VideoCapture ──→ frame BGR (640×480)
  │
  ▼
FaceDetector (OpenCV Haar) ──→ crop do rosto maior
  │
  ▼
EmbeddingExtractor (MobileNetV2) ──→ vetor 1280-d normalizado L2
  │
  ▼
TemporalSmoother (EMA) ──→ embedding suavizado
  │
  ▼
LatentMatcher (cosine similarity) ──→ score + label + threshold adaptativo
  │
  ├──→ OpenCV Overlay (tempo real na janela)
  └──→ Dashboard Streamlit (saved/dashboard_state.npz)
```

---

## Modules

| Módulo | Responsabilidade |
|---|---|
| `video_capture.py` | Captura threaded de webcam (non-blocking) |
| `face_detector.py` | Detecção de rosto leve via OpenCV Haar Cascade |
| `embedding_extractor.py` | MobileNetV2 sem cabeça → vetor 1280-d |
| `matcher.py` | Cosine similarity + threshold adaptativo + densidade |
| `temporal_smoothing.py` | EMA + buffers + métricas de estabilidade |
| `dashboard.py` | Streamlit + Plotly: PCA 2D, gráfico temporal |
| `main.py` | Orquestrador do pipeline |

---

## Usage

### Modo 1: Expressões com Label (ex: angry, happy, sad)

```bash
# 1. Gerar banco (dataset em reference_db/raw/train/<classe>/*.jpg)
python embedding_extractor.py --max-per-class 50  # teste rápido
python embedding_extractor.py                     # todas as imagens

# 2. Pipeline ao vivo
python main.py --skip-frames 2

# 3. Dashboard (opcional, terminal separado)
streamlit run dashboard.py
```

### Modo 2: Cat Mirror (sem label, matching puro)

```bash
# 1. Indexar gatos (apenas embeddings, sem classificação)
python embedding_extractor.py --cats --max-cats 200

# 2. Espelho de gato ao vivo
python main.py --cat-mode --skip-frames 2
```

**Funcionamento**: Seu rosto -> encontra o gato mais parecido no espaço latente -> mostra o gato na tela.

### Shortcuts

| Tecla | Ação |
|---|---|
| `q` | Sair |
| `s` | Snapshot do espaço latente |
| `r` | Resetar buffer temporal |

### CLI Options

```bash
--skip-frames 2       # Processa 1 a cada N frames
--ema-alpha 0.3       # Suavização temporal (0=máx, 1=sem)
--base-threshold 0.65 # Threshold de detecção
--cat-mode            # Modo espelho de gato
--no-dashboard        # Desabilita dashboard
```

---

## Custom Dataset

Aceita **qualquer dataset** organizado assim:

```
reference_db/raw/train/
  ├── classe1/
  │   ├── img001.jpg
  │   └── img002.jpg
  ├── classe2/
  │   └── img003.jpg
  └── ...
```

Para datasets sem label (ex: gatos), use `--cats` (flat folder).

---

## CPU Optimizations

- OpenCV Haar Cascade: ~1-3ms/frame
- MobileNetV2: ~20ms/frame em CPU
- Skip frames: processa 1 a cada N
- Thread dedicada para webcam (zero blocking)
- Dashboard é processo separado, não afeta FPS
- PCA ao invés de UMAP (muito mais leve)
- Buffer limitado (100 frames)

