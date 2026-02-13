"""
Real-time dashboard using Streamlit + Plotly.
"""

import time
from pathlib import Path
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="Nova Latent Rec - Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

DASHBOARD_STATE_PATH = Path("saved/dashboard_state.npz")
REFRESH_INTERVAL = 1.0


def load_state() -> dict | None:
    if not DASHBOARD_STATE_PATH.exists():
        return None
    try:
        data = np.load(DASHBOARD_STATE_PATH, allow_pickle=True)
        return {k: data[k] for k in data.files}
    except Exception:
        return None


def build_pca_plot(
    ref_embeddings: np.ndarray,
    ref_labels: np.ndarray,
    centroids: np.ndarray,
    centroid_labels: np.ndarray,
    live_embeddings: np.ndarray,
    triggered: bool = False,
    best_label: str = "",
) -> go.Figure:
    max_ref = 500
    if len(ref_embeddings) > max_ref:
        idx = np.random.choice(len(ref_embeddings), max_ref, replace=False)
        ref_embeddings_sample = ref_embeddings[idx]
        ref_labels_sample = ref_labels[idx]
    else:
        ref_embeddings_sample = ref_embeddings
        ref_labels_sample = ref_labels

    all_points = [ref_embeddings_sample, centroids]
    n_ref = len(ref_embeddings_sample)
    n_cent = len(centroids)
    n_live = 0

    if len(live_embeddings) > 0:
        all_points.append(live_embeddings)
        n_live = len(live_embeddings)

    combined = np.vstack(all_points)

    pca = PCA(n_components=2)
    projected = pca.fit_transform(combined)

    ref_2d = projected[:n_ref]
    cent_2d = projected[n_ref:n_ref + n_cent]
    live_2d = projected[n_ref + n_cent:] if n_live > 0 else np.empty((0, 2))

    fig = go.Figure()

    # Pontos de referência (colorizados por classe)
    unique_labels = sorted(set(ref_labels_sample))
    colors = [
        "#636EFA", "#EF553B", "#00CC96", "#AB63FA",
        "#FFA15A", "#19D3F3", "#FF6692", "#B6E880",
    ]
    for i, label in enumerate(unique_labels):
        mask = ref_labels_sample == label
        fig.add_trace(go.Scatter(
            x=ref_2d[mask, 0], y=ref_2d[mask, 1],
            mode="markers",
            name=f"Ref: {label}",
            marker=dict(size=4, opacity=0.3, color=colors[i % len(colors)]),
            hovertemplate=f"{label}<extra></extra>",
        ))

    # Centroides
    fig.add_trace(go.Scatter(
        x=cent_2d[:, 0], y=cent_2d[:, 1],
        mode="markers+text",
        name="Centroides",
        text=[str(cl) for cl in centroid_labels],
        textposition="top center",
        marker=dict(size=14, symbol="diamond", color="white",
                    line=dict(width=2, color="black")),
    ))

    # Frames ao vivo
    if n_live > 0:
        live_color = "red" if triggered else "yellow"
        fig.add_trace(go.Scatter(
            x=live_2d[:, 0], y=live_2d[:, 1],
            mode="markers",
            name="Live frames",
            marker=dict(
                size=np.linspace(3, 10, n_live),  # mais recente = maior
                color=live_color,
                opacity=np.linspace(0.2, 1.0, n_live),
                line=dict(width=1, color="black"),
            ),
        ))

        # Destaque no último ponto
        if triggered:
            fig.add_trace(go.Scatter(
                x=[live_2d[-1, 0]], y=[live_2d[-1, 1]],
                mode="markers",
                name=f"Detectado: {best_label}",
                marker=dict(size=20, color="red", symbol="star",
                            line=dict(width=2, color="gold")),
            ))

    fig.update_layout(
        title="Espaço Latente (PCA 2D)",
        template="plotly_dark",
        height=500,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.3),
        margin=dict(l=20, r=20, t=40, b=20),
    )

    return fig


def build_temporal_plot(frames: list, scores: list, labels: list, threshold: float) -> go.Figure:
    """Gráfico temporal da similaridade ao longo do tempo."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=frames, y=scores,
        mode="lines+markers",
        name="Similaridade",
        line=dict(color="#00CC96", width=2),
        marker=dict(size=3),
    ))

    # Linha de threshold
    if frames:
        fig.add_hline(
            y=threshold,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Threshold: {threshold:.3f}",
        )

    # Colore pontos acima do threshold
    above = [(f, s) for f, s in zip(frames, scores) if s > threshold]
    if above:
        af, asc = zip(*above)
        fig.add_trace(go.Scatter(
            x=list(af), y=list(asc),
            mode="markers",
            name="Acima do threshold",
            marker=dict(size=8, color="red", symbol="circle"),
        ))

    fig.update_layout(
        title="Similaridade Temporal",
        xaxis_title="Frame",
        yaxis_title="Score",
        template="plotly_dark",
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
        yaxis=dict(range=[0, 1]),
    )

    return fig


# ─── Interface Streamlit ──────────────────────────────────────────────
def main():
    st.title("🔬 Nova Latent Rec — Dashboard")
    st.caption("Visualização em tempo real do espaço latente e métricas de detecção")

    # Sidebar com controles
    with st.sidebar:
        st.header("⚙️ Configurações")
        refresh = st.slider("Intervalo de atualização (s)", 0.5, 5.0, REFRESH_INTERVAL, 0.5)
        show_ref = st.checkbox("Mostrar pontos de referência", True)
        st.divider()
        st.header("📊 Métricas ao vivo")
        metric_placeholder = st.empty()

    # Placeholders para atualização
    col1, col2 = st.columns([3, 2])

    with col1:
        pca_placeholder = st.empty()
    with col2:
        temporal_placeholder = st.empty()

    status_placeholder = st.empty()
    scores_placeholder = st.empty()

    # Loop de atualização
    while True:
        state = load_state()

        if state is None:
            status_placeholder.warning(
                "⏳ Aguardando dados... Execute `python main.py` para iniciar o pipeline."
            )
            time.sleep(refresh)
            st.rerun()

        # Extrai dados
        ref_embeddings = state.get("ref_embeddings", np.empty((0, 1280)))
        ref_labels = state.get("ref_labels", np.array([]))
        centroids = state.get("centroids", np.empty((0, 1280)))
        centroid_labels = state.get("centroid_labels", np.array([]))
        live_embeddings = state.get("live_embeddings", np.empty((0, 1280)))
        frames = state.get("frames", np.array([]))
        scores = state.get("scores", np.array([]))
        labels = state.get("labels", np.array([]))
        threshold = float(state.get("threshold", np.array(0.75)))
        triggered = bool(state.get("triggered", np.array(False)))
        best_label = str(state.get("best_label", np.array("")))
        best_score = float(state.get("best_score", np.array(0.0)))
        stability = float(state.get("stability", np.array(0.0)))
        density = float(state.get("density", np.array(0.0)))

        # Métricas na sidebar
        with metric_placeholder.container():
            st.metric("Expressão", best_label.upper() if best_label else "—")
            st.metric("Score", f"{best_score:.3f}")
            st.metric("Threshold", f"{threshold:.3f}")
            st.metric("Estabilidade", f"{stability:.1%}")
            st.metric("Densidade local", f"{density:.3f}")
            st.metric("Frames no buffer", len(live_embeddings))

        # PCA plot
        if show_ref and len(ref_embeddings) > 0:
            pca_fig = build_pca_plot(
                ref_embeddings, ref_labels, centroids, centroid_labels,
                live_embeddings, triggered, best_label,
            )
        elif len(live_embeddings) > 0:
            # Sem referência, mostra só live + centroides
            pca_fig = build_pca_plot(
                centroids, centroid_labels, centroids, centroid_labels,
                live_embeddings, triggered, best_label,
            )
        else:
            pca_fig = go.Figure()
            pca_fig.update_layout(title="Aguardando embeddings...", template="plotly_dark")

        pca_placeholder.plotly_chart(pca_fig, use_container_width=True)

        # Gráfico temporal
        temporal_fig = build_temporal_plot(
            list(frames), list(scores), list(labels), threshold,
        )
        temporal_placeholder.plotly_chart(temporal_fig, use_container_width=True)

        # Tabela de scores por expressão
        all_scores = state.get("all_scores", None)
        if all_scores is not None:
            all_scores_dict = all_scores.item() if hasattr(all_scores, "item") else {}
            if all_scores_dict:
                with scores_placeholder.container():
                    st.subheader("Scores por Expressão")
                    cols = st.columns(len(all_scores_dict))
                    for i, (lbl, sc) in enumerate(sorted(all_scores_dict.items(),
                                                          key=lambda x: -x[1])):
                        with cols[i]:
                            delta = "🔥" if sc > threshold else ""
                            st.metric(lbl.capitalize(), f"{sc:.3f}", delta)

        status_placeholder.success(
            f"✅ Pipeline ativo | Expressão: **{best_label}** | "
            f"Score: **{best_score:.3f}** | {'🔥 DETECTADO!' if triggered else '—'}"
        )

        time.sleep(refresh)
        st.rerun()


if __name__ == "__main__":
    main()
