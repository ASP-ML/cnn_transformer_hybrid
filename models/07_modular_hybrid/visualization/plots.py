import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import torch
import mne
from scipy import stats
from sklearn.manifold import TSNE

# =========================
# IEEE TNSRE Figure Formatting
# =========================
IEEE_COL_W  = 3.5    # single-column figure width (inches)
IEEE_DCOL_W = 7.16   # double-column figure width (inches)

mpl.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset":  "dejavusans",
    "font.size":         14,
    "axes.titlesize":    14,
    "axes.labelsize":    14,
    "xtick.labelsize":   12,
    "ytick.labelsize":   12,
    "legend.fontsize":   12,
    "lines.linewidth":   1.5,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.02,
    "figure.dpi":        150,
    "axes.linewidth":    0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

def ieee_savefig(fig, path_stem, vector=True, dpi=300):
    """Save figure in IEEE-compliant format. Saves BOTH .pdf and .png.
    Robust against Windows file locks.
    """
    p = Path(str(path_stem))
    p = p.with_suffix('')
    
    # Save PDF
    pdf_path = p.with_suffix('.pdf')
    for i in range(100):
        try:
            fig.savefig(pdf_path, format='pdf', bbox_inches='tight', pad_inches=0.02)
            break
        except PermissionError:
            pdf_path = p.parent / f"{p.stem}_{i}.pdf"
            
    # Save PNG
    png_path = p.with_suffix('.png')
    for i in range(100):
        try:
            fig.savefig(png_path, format='png', dpi=dpi, bbox_inches='tight', pad_inches=0.02)
            break
        except PermissionError:
            png_path = p.parent / f"{p.stem}_{i}.png"
            
    plt.close(fig)

def plot_confusion_with_text(cm, class_names, out_path, cmap='Blues'):
    """
    Plot confusion matrix with annotations (IEEE TNSRE format).
    """
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(IEEE_COL_W, IEEE_COL_W * 0.88))
    im = ax.imshow(cm, cmap=cmap)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names)
    ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names)

    vmax = cm.max() if cm.size else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha='center', va='center',
                    color='white' if cm[i, j] > vmax/2 else 'black',
                    fontsize=14, fontweight='bold')

    plt.tight_layout()
    ieee_savefig(fig, out_path, vector=False, dpi=300)

def channel_saliency(model, xb, target_class=None):
    """
    Importancia por canal basada en |∂score/∂x| promedio en el tiempo.
    Permite parametrizar por clase y sujeto (pasando los datos de ese sujeto).
    xb: tensor (1, C, T) en GPU o (B, C, T). Si es B > 1, calcula promedio.
    target_class: Clase específica para extraer la atención (0: Left, 1: Right).
    """
    model.eval()
    if xb.dim() == 2:
        xb = xb.unsqueeze(0)
    xb = xb.clone().detach().requires_grad_(True)

    logits = model(xb)
    if target_class is None:
        cls = logits.argmax(1)
    else:
        # Forzamos la clase para todos los elementos del batch
        cls = torch.tensor([int(target_class)] * xb.shape[0], device=xb.device)
    
    # Sumar el score para todo el batch sobre la clase indicada
    score = logits[torch.arange(xb.shape[0]), cls].sum()

    model.zero_grad(set_to_none=True)
    if xb.grad is not None:
        xb.grad.zero_()
    score.backward()

    # grad: (B, C, T) -> abs() -> promedio temporal (B, C) -> promedio batch (C,)
    grad = xb.grad.detach()
    sal = grad.abs().mean(dim=2).mean(dim=0)
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    return sal.cpu().numpy()

def make_mne_info_8ch(sfreq: float, expected_channels: list):
    """
    Crea un Info de MNE con los 8 canales motores.
    """
    info = mne.create_info(
        ch_names=expected_channels,
        sfreq=float(sfreq),
        ch_types="eeg"
    )
    try:
        montage = mne.channels.make_standard_montage("standard_1020")
        info.set_montage(montage)
    except Exception:
        pass
    return info

def plot_topomap_from_values(values, info, out_path: Path,
                             cmap="Reds", cbar_label="Value",
                             vmin=None, vmax=None):
    """
    Draw and save a topomap from per-channel values (IEEE TNSRE format).
    values: array (n_channels,)
    """
    values = np.asarray(values, dtype=float)
    fig, ax = plt.subplots(figsize=(IEEE_COL_W, IEEE_COL_W * 0.95))
    im, _ = mne.viz.plot_topomap(
        values, info, axes=ax, show=False, cmap=cmap
    )
    if (vmin is not None) or (vmax is not None):
        im.set_clim(vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label(cbar_label)
    plt.tight_layout()
    ieee_savefig(fig, out_path, vector=False, dpi=300)
    print(f"  Topomap saved: {out_path}")

def compute_channel_pvalues_lr(X, y):
    """
    P-values por canal para la diferencia left vs right.
    X: (N, C, T) | y: (N,) con labels 0=left, 1=right
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    left = X[y == 0]
    right = X[y == 1]

    if (left.size == 0) or (right.size == 0):
        return np.ones(X.shape[1], dtype=float)

    feat_left = (left ** 2).mean(axis=2)
    feat_right = (right ** 2).mean(axis=2)

    pvals = []
    for ch in range(feat_left.shape[1]):
        _, p = stats.ttest_ind(
            feat_left[:, ch],
            feat_right[:, ch],
            equal_var=False
        )
        pvals.append(p)
    return np.array(pvals, dtype=float)

def compute_tsne_embeddings(model, X_data, device, n_components=2, perplexity=30):
    """
    Calcula t-SNE embeddings basados en la salida CLS del modelo Transformer.
    """
    model.eval()
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(X_data), 64):
            xb = torch.tensor(X_data[i:i+64], dtype=torch.float32, device=device)
            # Extracción del CLS Token adaptada del modelo original
            z = model.conv_t(xb)
            z = model.proj(z)
            z = z.transpose(1, 2)

            B, L, D = z.shape
            if model.pos_encoding is None or model.pos_encoding.shape[0] != L or model.pos_encoding.shape[1] != D:
                pos_enc = model._positional_encoding(L, D).to(z.device)
            else:
                pos_enc = model.pos_encoding
            z = z + pos_enc[None, :, :]

            cls_tok = model.cls.expand(B, -1, -1)
            z_with_cls = torch.cat([cls_tok, z], dim=1)

            z_enc, _ = model.encoder(z_with_cls)
            cls_out = z_enc[:, 0, :]
            embeddings.append(cls_out.cpu().numpy())
            
    embeddings = np.concatenate(embeddings, axis=0)
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    tsne_result = tsne.fit_transform(embeddings)
    return tsne_result, embeddings

def plot_tsne(tsne_result, y_true, out_path: Path):
    """
    Dibuja los resultados de t-SNE
    """
    fig, ax = plt.subplots(figsize=(IEEE_COL_W, IEEE_COL_W))
    scatter = ax.scatter(tsne_result[:, 0], tsne_result[:, 1], c=y_true, cmap='coolwarm', alpha=0.7, edgecolors='k', s=30)
    ax.set_xlabel('t-SNE Component 1')
    ax.set_ylabel('t-SNE Component 2')
    
    # Legend
    handles, labels = scatter.legend_elements(prop="colors")
    ax.legend(handles, ['Left Hand', 'Right Hand'], title="Classes")
    
    plt.tight_layout()
    ieee_savefig(fig, out_path, vector=True, dpi=300)
    print(f"  t-SNE Plot saved: {out_path}")


def plot_class_conditional_attention(attn_weights, y_true, y_pred, out_dir, tag):
    import matplotlib.pyplot as plt
    import numpy as np
    
    correct_mask = (y_true == y_pred)
    if not np.any(correct_mask): return
    
    attn_correct = attn_weights[correct_mask]
    y_correct = y_true[correct_mask]
    
    for cls_val, cls_name, color in [(0, 'Left', 'blue'), (1, 'Right', 'red')]:
        mask = (y_correct == cls_val)
        if np.any(mask):
            attn_mean = attn_correct[mask].mean(axis=0)
            fig, ax = plt.subplots(figsize=(IEEE_COL_W*1.5, IEEE_COL_W*0.6))
            ax.plot(attn_mean, color=color, linewidth=1.5)
            ax.set_xlabel("Time step")
            ax.set_ylabel("Attention Weight")
            ieee_savefig(fig, out_dir / f"attention_{cls_name.lower()}_{tag}.pdf", vector=True)
            
def plot_subject_saliency_topomap(model_to_probe, xb, info_topo, out_path):
    from visualization.plots import channel_saliency, plot_topomap_from_values
    import numpy as np
    
    saliency = channel_saliency(model_to_probe, xb, target_class=None)
    
    plot_topomap_from_values(
        saliency, info_topo, out_path=out_path,
        cmap="Reds", cbar_label="Grad Magnitude"
    )
