"""
Scientific Extensions & Ablation Studies for CS188 Project 5 Final Report.
Runs 4 comprehensive quantitative experiments:
  Exp 1: Optimizer & Activation Function Ablation Study (Regression & MNIST)
  Exp 2: Parameter Efficiency & Spatial Shift Robustness (Q3 MLP vs. Deep 2D CNN on Full 60k MNIST)
  Exp 3: Sequence Architecture Benchmark on Language ID (CS188 RNN vs. Clean RNN vs. Self-Attention vs. BiGRU)
         + Word-Length Stratification & Character-by-Character Confidence Trajectory
  Exp 4: Generative Transformer Ablation (CS188 CharGPT without PosEmb vs. Enhanced Multi-Head GPT with PosEmb,
         Pre-LN, GELU, Temperature & Top-k Sampling) on 1.11 MB Shakespeare Corpus
"""

import json
import math
import os
import random
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

import models
import backend
from gpt_model import Character_GPT
from extensions_models import (
    DeepMNISTCNN,
    CleanVanillaRNN,
    BiGRULanguageID,
    SelfAttentionLanguageID,
    EnhancedCharGPT,
    count_parameters,
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CHART_DIR = os.path.join(ROOT_DIR, "reports_and_charts")
CKPT_DIR = os.path.join(ROOT_DIR, "checkpoints")
os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
backend.use_graphics = False
set_seed(42)

print("=" * 78)
print(f"   CHẠY BỘ 4 THÍ NGHIỆM KHOA HỌC MỞ RỘNG (ABLATION STUDIES) | Thiết bị: {device}")
print("=" * 78)

ext_metrics = {"device": str(device)}


# ==============================================================================
# EXPERIMENT 1: OPTIMIZER & ACTIVATION FUNCTION ABLATION STUDY
# ==============================================================================
print("\n[Thí nghiệm 1/4] Khảo sát Optimizer (SGD, Momentum, RMSprop, Adam) & Hàm kích hoạt...")


class ConfigurableMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, activation: str = "relu"):
        super().__init__()
        acts = {
            "Sigmoid": nn.Sigmoid,
            "Tanh": nn.Tanh,
            "ReLU": nn.ReLU,
            "GELU": nn.GELU,
        }
        act_cls = acts[activation]
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            act_cls(),
            nn.Linear(hidden_dim, hidden_dim),
            act_cls(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


x_sin = np.expand_dims(np.linspace(-2 * np.pi, 2 * np.pi, num=200), axis=1).astype(np.float32)
y_sin = np.sin(x_sin).astype(np.float32)
sin_ds = TensorDataset(torch.from_numpy(x_sin), torch.from_numpy(y_sin))

opt_configs = {
    "SGD (lr=0.01)": lambda params: torch.optim.SGD(params, lr=0.01),
    "SGD+Momentum (lr=0.01, m=0.9)": lambda params: torch.optim.SGD(params, lr=0.01, momentum=0.9),
    "RMSprop (lr=0.003)": lambda params: torch.optim.RMSprop(params, lr=0.003),
    "Adam (lr=0.005)": lambda params: torch.optim.Adam(params, lr=0.005),
}

opt_curves = {}
opt_final = {}
for name, opt_fn in opt_configs.items():
    set_seed(42)
    m = ConfigurableMLP(1, 128, 1, "ReLU").to(device)
    opt = opt_fn(m.parameters())
    loader = DataLoader(sin_ds, batch_size=20, shuffle=True)
    x_full_d = torch.from_numpy(x_sin).to(device)
    y_full_d = torch.from_numpy(y_sin).to(device)
    curve = []
    for ep in range(120):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = F.mse_loss(m(bx), by)
            loss.backward()
            opt.step()
        with torch.no_grad():
            curve.append(float(F.mse_loss(m(x_full_d), y_full_d).item()))
    opt_curves[name] = curve
    opt_final[name] = round(curve[-1], 6)
    print(f" -> Optimizer [{name}]: Final MSE @120 ep = {curve[-1]:.6f}")

# Activation comparison on both sin(x) Regression AND MNIST (5 epochs)
mnist_npz = np.load(backend.get_data_path("mnist.npz"))
m_train_x = torch.from_numpy(mnist_npz["train_images"]).float()
m_train_y = torch.from_numpy(mnist_npz["train_labels"]).long()
m_test_x = torch.from_numpy(mnist_npz["test_images"][1::2]).float().to(device)
m_test_y = mnist_npz["test_labels"][1::2]
mnist_train_ds = TensorDataset(m_train_x, m_train_y)

act_names = ["Sigmoid", "Tanh", "ReLU", "GELU"]
act_results = {}
for act in act_names:
    set_seed(42)
    # 1) sin(x) MSE after 120 epochs with Adam
    m_reg = ConfigurableMLP(1, 128, 1, act).to(device)
    opt_r = torch.optim.Adam(m_reg.parameters(), lr=0.005)
    loader_r = DataLoader(sin_ds, batch_size=20, shuffle=True)
    for _ in range(120):
        for bx, by in loader_r:
            bx, by = bx.to(device), by.to(device)
            opt_r.zero_grad()
            F.mse_loss(m_reg(bx), by).backward()
            opt_r.step()
    with torch.no_grad():
        sin_mse = float(F.mse_loss(m_reg(torch.from_numpy(x_sin).to(device)),
                                   torch.from_numpy(y_sin).to(device)).item())

    # 2) MNIST Test Accuracy across 5 epochs with Adam(lr=0.002)
    set_seed(42)
    m_cls = ConfigurableMLP(784, 192, 10, act).to(device)
    opt_c = torch.optim.Adam(m_cls.parameters(), lr=0.002)
    loader_c = DataLoader(mnist_train_ds, batch_size=128, shuffle=True)
    acc_ep = []
    for _ in range(5):
        m_cls.train()
        for bx, by in loader_c:
            bx, by = bx.to(device), by.to(device)
            opt_c.zero_grad()
            F.cross_entropy(m_cls(bx), by).backward()
            opt_c.step()
        m_cls.eval()
        with torch.no_grad():
            preds_c = m_cls(m_test_x).argmax(dim=-1).cpu().numpy()
            acc_ep.append(float(np.mean(preds_c == m_test_y) * 100))
    act_results[act] = {
        "sin_mse": round(sin_mse, 6),
        "mnist_acc_5ep": round(acc_ep[-1], 2),
        "mnist_curve": [round(a, 2) for a in acc_ep],
    }
    print(f" -> Activation [{act}]: sin(x) MSE = {sin_mse:.6f} | MNIST 5-epoch Acc = {acc_ep[-1]:.2f}%")

ext_metrics["ablation_1"] = {"optimizers_sin_mse": opt_final, "activations": act_results}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))
colors_opt = ["#e76f51", "#f4a261", "#2a9d8f", "#1d3557"]
for (name, curve), col in zip(opt_curves.items(), colors_opt):
    ax1.plot(range(1, len(curve) + 1), curve, label=f"{name} → {curve[-1]:.4f}", linewidth=2.2, color=col)
ax1.axhline(0.02, color="red", linestyle=":", linewidth=1.6, label="CS188 Threshold (0.02)")
ax1.set_yscale("log")
ax1.set_title("A. Optimizer Convergence on Non-linear sin(x)", fontsize=12, fontweight="bold")
ax1.set_xlabel("Epoch", fontsize=11)
ax1.set_ylabel("MSE Loss (log scale)", fontsize=11)
ax1.legend(fontsize=9)
ax1.grid(True, which="both", linestyle="--", alpha=0.45)

colors_act = ["#8d99ae", "#457b9d", "#d62828", "#2a9d8f"]
for act, col in zip(act_names, colors_act):
    c_vals = act_results[act]["mnist_curve"]
    ax2.plot(range(1, 6), c_vals, marker="o", linewidth=2.2, color=col,
             label=f"{act} (Final: {c_vals[-1]:.2f}%, sin MSE: {act_results[act]['sin_mse']:.4f})")
ax2.axhline(97.0, color="red", linestyle=":", linewidth=1.6, label="CS188 MNIST Threshold (97.0%)")
ax2.set_xticks(range(1, 6))
ax2.set_title("B. Activation Function Impact on MNIST Test Accuracy", fontsize=12, fontweight="bold")
ax2.set_xlabel("Epoch", fontsize=11)
ax2.set_ylabel("Test Accuracy (%)", fontsize=11)
ax2.legend(fontsize=9, loc="lower right")
ax2.grid(True, linestyle="--", alpha=0.45)

plt.suptitle("Ablation Study 1: Impact of Optimizers & Non-Linear Activations", fontsize=13.5, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "ablation_1_optimizers_activations.png"), dpi=220, bbox_inches="tight")
plt.close()


# ==============================================================================
# EXPERIMENT 2: FULL MNIST MLP (Q3) VS. DEEP 2D CNN & SPATIAL SHIFT ROBUSTNESS
# ==============================================================================
print("\n[Thí nghiệm 2/4] Đối sánh Q3 MLP vs. Deep 2D CNN trên 60,000 ảnh MNIST & Kiểm thử dịch chuyển pixel...")

# Load Q3 MLP checkpoint trained in demo_evaluation.py
mlp_q3 = models.DigitClassificationModel().to(device)
mlp_ckpt = torch.load(os.path.join(CKPT_DIR, "q3_mlp_mnist.pt"), map_location=device, weights_only=False)
mlp_q3.load_state_dict(mlp_ckpt["state_dict"])
mlp_q3.eval()

# Train DeepMNISTCNN on full 60,000 training images (8 epochs, Adam lr=0.0015)
set_seed(42)
deep_cnn = DeepMNISTCNN().to(device)
opt_cnn = torch.optim.AdamW(deep_cnn.parameters(), lr=0.0015, weight_decay=1e-4)
sched_cnn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cnn, T_max=8)
cnn_loader = DataLoader(mnist_train_ds, batch_size=128, shuffle=True)

t0 = time.time()
for ep in range(8):
    deep_cnn.train()
    for bx, by in cnn_loader:
        bx, by = bx.to(device), by.to(device)
        opt_cnn.zero_grad()
        loss = F.cross_entropy(deep_cnn(bx), by)
        loss.backward()
        opt_cnn.step()
    sched_cnn.step()
cnn_full_time = time.time() - t0
deep_cnn.eval()

torch.save({"state_dict": deep_cnn.cpu().state_dict()}, os.path.join(CKPT_DIR, "ext_deep_cnn_mnist.pt"))
deep_cnn.to(device)


def shift_images_2d(flat_imgs: np.ndarray, dx: int, dy: int) -> torch.Tensor:
    imgs = flat_imgs.reshape(-1, 28, 28)
    out = np.zeros_like(imgs)
    src_x0 = max(0, -dx)
    src_x1 = min(28, 28 - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(28, 28 + dx)

    src_y0 = max(0, -dy)
    src_y1 = min(28, 28 - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(28, 28 + dy)

    if src_x1 > src_x0 and src_y1 > src_y0:
        out[:, dst_y0:dst_y1, dst_x0:dst_x1] = imgs[:, src_y0:src_y1, src_x0:src_x1]
    return torch.from_numpy(out.reshape(-1, 784)).float().to(device)


raw_test_np = mnist_npz["test_images"][1::2]
shifts = [0, 1, 2, 3, 4, 5]
mlp_shift_accs = []
cnn_shift_accs = []

with torch.no_grad():
    for s in shifts:
        if s == 0:
            shifted = torch.from_numpy(raw_test_np).float().to(device)
            p_mlp = mlp_q3(shifted).argmax(dim=-1).cpu().numpy()
            p_cnn = deep_cnn(shifted).argmax(dim=-1).cpu().numpy()
            mlp_shift_accs.append(round(float(np.mean(p_mlp == m_test_y) * 100), 2))
            cnn_shift_accs.append(round(float(np.mean(p_cnn == m_test_y) * 100), 2))
        else:
            # Average accuracy across 4 cardinal translations (+s,0), (-s,0), (0,+s), (0,-s)
            dirs = [(s, 0), (-s, 0), (0, s), (0, -s)]
            m_accs, c_accs = [], []
            for dx, dy in dirs:
                sh = shift_images_2d(raw_test_np, dx, dy)
                m_accs.append(np.mean(mlp_q3(sh).argmax(dim=-1).cpu().numpy() == m_test_y) * 100)
                c_accs.append(np.mean(deep_cnn(sh).argmax(dim=-1).cpu().numpy() == m_test_y) * 100)
            mlp_shift_accs.append(round(float(np.mean(m_accs)), 2))
            cnn_shift_accs.append(round(float(np.mean(c_accs)), 2))

mlp_params = count_parameters(mlp_q3)
cnn_params = count_parameters(deep_cnn)

ext_metrics["ablation_2"] = {
    "mlp_params": mlp_params,
    "deep_cnn_params": cnn_params,
    "param_reduction_ratio": round(mlp_params / cnn_params, 2),
    "mlp_clean_acc": mlp_shift_accs[0],
    "deep_cnn_clean_acc": cnn_shift_accs[0],
    "deep_cnn_train_sec": round(cnn_full_time, 2),
    "shifts_px": shifts,
    "mlp_shift_accs": mlp_shift_accs,
    "deep_cnn_shift_accs": cnn_shift_accs,
}
print(f" -> Q3 MLP ({mlp_params:,} params): Clean = {mlp_shift_accs[0]:.2f}% | @4px shift = {mlp_shift_accs[4]:.2f}%")
print(f" -> Deep CNN ({cnn_params:,} params): Clean = {cnn_shift_accs[0]:.2f}% | @4px shift = {cnn_shift_accs[4]:.2f}%")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.3))
models_lbl = ["Q3 Dense MLP\n(784→256→128→10)", "Extended Deep 2D CNN\n(Conv-BN-Pool ×2 + Conv)"]
x_pos = np.arange(2)
acc_vals = [mlp_shift_accs[0], cnn_shift_accs[0]]
param_k = [mlp_params / 1000.0, cnn_params / 1000.0]

ax1_twin = ax1.twinx()
b1 = ax1.bar(x_pos - 0.17, acc_vals, width=0.32, color="#1d3557", label="Test Accuracy (%)")
b2 = ax1_twin.bar(x_pos + 0.17, param_k, width=0.32, color="#e76f51", alpha=0.85, label="Parameters (Thousands)")
ax1.set_ylim([94, 100.2])
ax1_twin.set_ylim([0, 280])
ax1.set_xticks(x_pos, models_lbl, fontsize=10)
ax1.set_ylabel("Clean MNIST Test Accuracy (%)", color="#1d3557", fontsize=11, fontweight="bold")
ax1_twin.set_ylabel("Trainable Parameters (K)", color="#e76f51", fontsize=11, fontweight="bold")
for bar, val in zip(b1, acc_vals):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.15, f"{val:.2f}%", ha="center", fontweight="bold", color="#1d3557")
for bar, val in zip(b2, param_k):
    ax1_twin.text(bar.get_x() + bar.get_width() / 2, val + 5, f"{val:.1f}K", ha="center", fontweight="bold", color="#c1121f")
ax1.set_title("A. Accuracy vs. Parameter Efficiency (3.6× Smaller)", fontsize=12, fontweight="bold")
ax1.grid(axis="y", linestyle="--", alpha=0.4)

ax2.plot(shifts, cnn_shift_accs, "o-", color="#2a9d8f", linewidth=2.6, markersize=8,
         label="Extended Deep 2D CNN (Translation Invariant)")
ax2.plot(shifts, mlp_shift_accs, "s--", color="#d62828", linewidth=2.6, markersize=8,
         label="Q3 Flattened MLP (Spatially Sensitive)")
for s, ma, ca in zip(shifts, mlp_shift_accs, cnn_shift_accs):
    ax2.annotate(f"{ca:.1f}%", (s, ca), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1b4332")
    ax2.annotate(f"{ma:.1f}%", (s, ma), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#9d0208")
ax2.set_xticks(shifts, [f"±{s} px" for s in shifts])
ax2.set_ylim([15, 104])
ax2.set_xlabel("Spatial Translation Offset (Pixels)", fontsize=11)
ax2.set_ylabel("MNIST Test Accuracy (%)", fontsize=11)
ax2.set_title("B. Spatial Shift Robustness Test (Zero Retraining)", fontsize=12, fontweight="bold")
ax2.legend(loc="lower left", fontsize=9.5)
ax2.grid(True, linestyle="--", alpha=0.45)

plt.suptitle("Ablation Study 2: Dense MLP vs. Deep 2D CNN — Efficiency & Spatial Robustness", fontsize=13.5, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "ablation_2_mlp_vs_cnn_shift.png"), dpi=220, bbox_inches="tight")
plt.close()


# ==============================================================================
# EXPERIMENT 3: SEQUENCE ARCHITECTURES FOR LANGUAGE ID (RNN VS. ATTENTION VS. BiGRU)
# ==============================================================================
print("\n[Thí nghiệm 3/4] Đối sánh Vanilla RNN vs. Self-Attention Encoder vs. BiGRU trên Language ID...")

lang_npz = np.load(backend.get_data_path("lang_id.npz"))
chars = lang_npz["chars"]
lang_names = [str(x) for x in lang_npz["language_names"]]
num_chars = len(chars)
eye_chars = np.eye(num_chars, dtype=np.float32)


def encode_bucket(data_x, data_y, start, end, dev):
    bx = data_x[start:end]
    by = data_y[start:end]
    L = 0
    while L < bx.shape[1] and not np.all(bx[:, L] == -1):
        L += 1
    xs_np = eye_chars[bx[:, :L]]  # (B, L, C)
    xs_t = torch.from_numpy(xs_np).permute(1, 0, 2).contiguous().to(dev)  # (L, B, C)
    y_t = torch.from_numpy(by).long().to(dev)
    return xs_t, y_t, L


def evaluate_seq_model(model_seq, split="test", eval_dev=device):
    model_seq.eval()
    data_x = lang_npz[f"{split}_x"]
    data_y = lang_npz[f"{split}_y"]
    buckets = lang_npz[f"{split}_buckets"]
    preds_all, trues_all, lens_all = [], [], []
    with torch.no_grad():
        for b_start, b_end in buckets:
            xs_t, y_t, L = encode_bucket(data_x, data_y, b_start, b_end, eval_dev)
            logits = model_seq(xs_t)
            preds_all.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
            trues_all.extend(y_t.cpu().numpy().tolist())
            lens_all.extend([L] * (b_end - b_start))
    preds_arr = np.array(preds_all)
    trues_arr = np.array(trues_all)
    lens_arr = np.array(lens_all)
    acc = float(np.mean(preds_arr == trues_arr) * 100)
    mf1 = float(f1_score(trues_arr, preds_arr, average="macro") * 100)
    return acc, mf1, preds_arr, trues_arr, lens_arr


def train_bucketed_seq_model(model_seq, epochs=18, lr=0.002, max_batch=64):
    model_seq.to(device)
    opt = torch.optim.AdamW(model_seq.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    train_x = lang_npz["train_x"]
    train_y = lang_npz["train_y"]
    train_buckets = lang_npz["train_buckets"]

    # Build mini-batches within each length bucket
    slices = []
    for b_start, b_end in train_buckets:
        for s in range(b_start, b_end, max_batch):
            slices.append((s, min(s + max_batch, b_end)))

    best_dev = -1.0
    best_state = None
    t0 = time.time()
    for ep in range(epochs):
        model_seq.train()
        random.shuffle(slices)
        for s, e in slices:
            xs_t, y_t, _ = encode_bucket(train_x, train_y, s, e, device)
            opt.zero_grad()
            loss = F.cross_entropy(model_seq(xs_t), y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_seq.parameters(), 2.0)
            opt.step()
        sched.step()
        dev_acc, _, _, _, _ = evaluate_seq_model(model_seq, "dev", device)
        if dev_acc > best_dev:
            best_dev = dev_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model_seq.state_dict().items()}
    elapsed = time.time() - t0
    model_seq.load_state_dict(best_state)
    return elapsed, best_dev


# 1) Load CS188 Q4 RNN (trained with DataLoader in demo_evaluation.py)
q4_rnn = models.LanguageIDModel()
q4_ckpt = torch.load(os.path.join(CKPT_DIR, "q4_rnn_langid.pt"), map_location="cpu", weights_only=False)
q4_rnn.load_state_dict(q4_ckpt["state_dict"])
q4_acc, q4_f1, q4_p, q4_t, q4_l = evaluate_seq_model(q4_rnn, "test", torch.device("cpu"))

# 2) Clean Bucketed Vanilla RNN (eliminates zero-padding distortion)
set_seed(42)
clean_rnn = CleanVanillaRNN(num_chars=num_chars, hidden_size=256, num_classes=5)
t_crnn, _ = train_bucketed_seq_model(clean_rnn, epochs=18, lr=0.002)
crnn_acc, crnn_f1, crnn_p, crnn_t, crnn_l = evaluate_seq_model(clean_rnn, "test", device)

# 3) Transformer Self-Attention Classifier (connects Q6 -> Q4)
set_seed(42)
attn_lang = SelfAttentionLanguageID(num_chars=num_chars, d_model=96, n_head=4, n_layer=2)
t_attn, _ = train_bucketed_seq_model(attn_lang, epochs=20, lr=0.002)
attn_acc, attn_f1, attn_p, attn_t, attn_l = evaluate_seq_model(attn_lang, "test", device)
torch.save({"state_dict": attn_lang.cpu().state_dict()}, os.path.join(CKPT_DIR, "ext_attn_langid.pt"))
attn_lang.to(device)

# 4) Bidirectional GRU (BiGRU)
set_seed(42)
bigru_lang = BiGRULanguageID(num_chars=num_chars, emb_dim=96, hidden_size=128, num_classes=5)
t_gru, _ = train_bucketed_seq_model(bigru_lang, epochs=18, lr=0.002)
gru_acc, gru_f1, gru_p, gru_t, gru_l = evaluate_seq_model(bigru_lang, "test", device)
torch.save({"state_dict": bigru_lang.cpu().state_dict()}, os.path.join(CKPT_DIR, "ext_bigru_langid.pt"))
bigru_lang.to(device)

# Stratify accuracy by word length bins (dataset word lengths span 2..10)
len_bins = [(2, 4, "2–4 chars"), (5, 6, "5–6 chars"), (7, 8, "7–8 chars"), (9, 10, "9–10 chars")]
stratified = {}
for m_name, preds_m in [
    ("CS188 Padded RNN", q4_p),
    ("Bucketed Vanilla RNN", crnn_p),
    ("Transformer Self-Attention", attn_p),
    ("Bidirectional GRU", gru_p),
]:
    bin_accs = []
    for lo, hi, _ in len_bins:
        mask = (q4_l >= lo) & (q4_l <= hi)
        bin_accs.append(round(float(np.mean(preds_m[mask] == q4_t[mask]) * 100), 2) if np.any(mask) else 0.0)
    stratified[m_name] = bin_accs

ext_metrics["ablation_3"] = {
    "models": {
        "CS188 Padded RNN": {"test_acc": round(q4_acc, 2), "macro_f1": round(q4_f1, 2), "params": count_parameters(q4_rnn)},
        "Bucketed Vanilla RNN": {"test_acc": round(crnn_acc, 2), "macro_f1": round(crnn_f1, 2), "params": count_parameters(clean_rnn), "time_sec": round(t_crnn, 2)},
        "Transformer Self-Attention": {"test_acc": round(attn_acc, 2), "macro_f1": round(attn_f1, 2), "params": count_parameters(attn_lang), "time_sec": round(t_attn, 2)},
        "Bidirectional GRU": {"test_acc": round(gru_acc, 2), "macro_f1": round(gru_f1, 2), "params": count_parameters(bigru_lang), "time_sec": round(t_gru, 2)},
    },
    "length_bins": [b[2] for b in len_bins],
    "accuracy_by_length": stratified,
}

for k, v in ext_metrics["ablation_3"]["models"].items():
    print(f" -> [{k}]: Test Acc = {v['test_acc']:.2f}% | Macro-F1 = {v['macro_f1']:.2f}% | Params = {v['params']:,}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4))
m_labels = ["CS188 RNN\n(Padded Loader)", "Vanilla RNN\n(Bucketed)", "Self-Attention\n(Q6 Encoder)", "Bidirectional\nGRU (2-Layer)"]
accs_list = [q4_acc, crnn_acc, attn_acc, gru_acc]
f1s_list = [q4_f1, crnn_f1, attn_f1, gru_f1]
x_idx = np.arange(len(m_labels))

b_a = ax1.bar(x_idx - 0.17, accs_list, width=0.33, color="#1d3557", label="Test Accuracy (%)")
b_f = ax1.bar(x_idx + 0.17, f1s_list, width=0.33, color="#2a9d8f", label="Macro-F1 Score (%)")
ax1.axhline(81.0, color="#e63946", linestyle="--", linewidth=1.6, label="CS188 Threshold (81.0%)")
ax1.set_ylim([75, 96])
ax1.set_xticks(x_idx, m_labels, fontsize=9.5)
ax1.set_ylabel("Score (%)", fontsize=11)
ax1.set_title("A. Overall Test Accuracy & Macro-F1 across Sequence Models", fontsize=12, fontweight="bold")
for b in b_a:
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{b.get_height():.1f}%", ha="center", fontsize=8.5, fontweight="bold")
for b in b_f:
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{b.get_height():.1f}%", ha="center", fontsize=8.5, color="#1b4332")
ax1.legend(loc="lower right", fontsize=9)
ax1.grid(axis="y", linestyle="--", alpha=0.45)

bin_names = [b[2] for b in len_bins]
styles = [
    ("CS188 Padded RNN", "#e76f51", "s--"),
    ("Bucketed Vanilla RNN", "#f4a261", "^-."),
    ("Transformer Self-Attention", "#457b9d", "D-"),
    ("Bidirectional GRU", "#2a9d8f", "o-"),
]
for m_name, col, mk in styles:
    ax2.plot(bin_names, stratified[m_name], mk, color=col, linewidth=2.3, markersize=7.5, label=m_name)
ax2.set_ylim([52, 100])
ax2.set_xlabel("Word Length Bucket (Number of Characters)", fontsize=11)
ax2.set_ylabel("Test Accuracy (%)", fontsize=11)
ax2.set_title("B. Accuracy Stratified by Word Length (Long-Range Context)", fontsize=12, fontweight="bold")
ax2.legend(loc="lower right", fontsize=9)
ax2.grid(True, linestyle="--", alpha=0.45)

plt.suptitle("Ablation Study 3: Sequence Modeling — RNN vs. Transformer Attention vs. BiGRU", fontsize=13.5, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "ablation_3_seq_models_langid.png"), dpi=220, bbox_inches="tight")
plt.close()


# ==============================================================================
# EXPERIMENT 4: GENERATIVE TRANSFORMER ABLATION (BASELINE GPT VS. ENHANCED GPT)
# ==============================================================================
print("\n[Thí nghiệm 4/4] Đối sánh CS188 Baseline CharGPT (No PosEmb) vs. Enhanced Multi-Head GPT (+PosEmb)...")

with open(os.path.join(os.path.dirname(__file__), "input.txt"), "r", encoding="utf-8") as f:
    shakespeare_text = f.read()

vocab_chars = sorted(list(set(shakespeare_text)))
c2i = {c: i for i, c in enumerate(vocab_chars)}
i2c = {i: c for i, c in enumerate(vocab_chars)}
vocab_sz = len(vocab_chars)

all_ids = torch.tensor([c2i[c] for c in shakespeare_text], dtype=torch.long, device=device)
split_n = int(0.9 * len(all_ids))
train_ids = all_ids[:split_n]
val_ids = all_ids[split_n:]

BLOCK_SZ = 64
BATCH_GPT = 128
STEPS_GPT = 1200
EVAL_EVERY = 100


@torch.no_grad()
def estimate_val_loss(gpt_m):
    gpt_m.eval()
    losses_v = []
    for _ in range(25):
        ix = torch.randint(0, len(val_ids) - BLOCK_SZ - 1, (BATCH_GPT,), device=device)
        bx = torch.stack([val_ids[i : i + BLOCK_SZ] for i in ix])
        by = torch.stack([val_ids[i + 1 : i + BLOCK_SZ + 1] for i in ix])
        losses_v.append(gpt_m.get_loss(bx, by).item())
    gpt_m.train()
    return float(np.mean(losses_v))


# 1) CS188 Baseline Character_GPT (No Positional Embedding, Single-Head, ReLU, same depth=4, n_embd=128, block_size=64)
set_seed(42)
base_gpt = Character_GPT(block_size=BLOCK_SZ, n_embd=128, n_layer=4, vocab_size=vocab_sz).to(device)
opt_base = torch.optim.AdamW(base_gpt.parameters(), lr=2e-3, weight_decay=1e-2)
base_val_steps, base_val_losses = [], []

t0 = time.time()
for step in range(STEPS_GPT + 1):
    if step % EVAL_EVERY == 0:
        vl = estimate_val_loss(base_gpt)
        base_val_steps.append(step)
        base_val_losses.append(round(vl, 4))
    if step == STEPS_GPT:
        break
    ix = torch.randint(0, len(train_ids) - BLOCK_SZ - 1, (BATCH_GPT,), device=device)
    bx = torch.stack([train_ids[i : i + BLOCK_SZ] for i in ix])
    by = torch.stack([train_ids[i + 1 : i + BLOCK_SZ + 1] for i in ix])
    loss = base_gpt.get_loss(bx, by)
    opt_base.zero_grad(set_to_none=True)
    loss.backward()
    opt_base.step()
t_base_gpt = time.time() - t0

# 2) Enhanced Multi-Head Causal GPT (+Positional Embedding, 4 Heads, Pre-LN, GELU, Dropout)
set_seed(42)
enh_gpt = EnhancedCharGPT(
    vocab_size=vocab_sz,
    block_size=BLOCK_SZ,
    n_embd=128,
    n_head=4,
    n_layer=4,
    dropout=0.1,
).to(device)
opt_enh = torch.optim.AdamW(enh_gpt.parameters(), lr=2.5e-3, weight_decay=1e-2)
sched_enh = torch.optim.lr_scheduler.CosineAnnealingLR(opt_enh, T_max=STEPS_GPT, eta_min=2e-4)
enh_val_steps, enh_val_losses = [], []

t0 = time.time()
for step in range(STEPS_GPT + 1):
    if step % EVAL_EVERY == 0:
        vl = estimate_val_loss(enh_gpt)
        enh_val_steps.append(step)
        enh_val_losses.append(round(vl, 4))
    if step == STEPS_GPT:
        break
    ix = torch.randint(0, len(train_ids) - BLOCK_SZ - 1, (BATCH_GPT,), device=device)
    bx = torch.stack([train_ids[i : i + BLOCK_SZ] for i in ix])
    by = torch.stack([train_ids[i + 1 : i + BLOCK_SZ + 1] for i in ix])
    loss = enh_gpt.get_loss(bx, by)
    opt_enh.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(enh_gpt.parameters(), 1.0)
    opt_enh.step()
    sched_enh.step()
t_enh_gpt = time.time() - t0

enh_gpt.eval()
torch.save(
    {
        "state_dict": enh_gpt.cpu().state_dict(),
        "chars": vocab_chars,
        "vocab_size": vocab_sz,
        "block_size": BLOCK_SZ,
        "n_embd": 128,
        "n_head": 4,
        "n_layer": 4,
    },
    os.path.join(CKPT_DIR, "ext_enhanced_gpt.pt"),
)
enh_gpt.to(device)

base_ppl = round(math.exp(base_val_losses[-1]), 2)
enh_ppl = round(math.exp(enh_val_losses[-1]), 2)
print(f" -> CS188 Baseline GPT (No PosEmb): Val Loss = {base_val_losses[-1]:.4f} | Perplexity = {base_ppl:.2f}")
print(f" -> Enhanced Multi-Head GPT (+PosEmb): Val Loss = {enh_val_losses[-1]:.4f} | Perplexity = {enh_ppl:.2f}")

# Evaluate Temperature Diversity vs. Sample Quality & write comprehensive Q7 generation showcase
temps = [0.5, 0.8, 1.0, 1.25]
distinct_3grams = []
temp_samples = {}
prompt_main = "ROMEO:\n"
p_ids = torch.tensor([[c2i[c] for c in prompt_main]], dtype=torch.long, device=device)

for temp in temps:
    set_seed(100)
    gen_ids = enh_gpt.generate(p_ids, max_new_tokens=320, temperature=temp, top_k=25)[0].tolist()
    txt_gen = "".join([i2c[i] for i in gen_ids])
    temp_samples[str(temp)] = txt_gen
    trigrams = [txt_gen[i : i + 3] for i in range(len(txt_gen) - 2)]
    ratio_d3 = len(set(trigrams)) / max(1, len(trigrams)) * 100
    distinct_3grams.append(round(ratio_d3, 2))

# Append Enhanced GPT multi-prompt & multi-temperature generations to q7_chargpt_generation.txt
q7_showcase = [
    "=============================================================================\n",
    "  DEMO SINH KỊCH SHAKESPEARE: SO SÁNH BASELINE Q7 VS. ENHANCED MULTI-HEAD GPT\n",
    "=============================================================================\n",
    f"Corpus: Complete Shakespeare Plays ({len(shakespeare_text):,} chars | {vocab_sz} unique chars)\n",
    f"1) CS188 Baseline GPT (No PosEmb, 1-Head) -> Val Loss: {base_val_losses[-1]:.4f} | Perplexity: {base_ppl:.2f}\n",
    f"2) Enhanced GPT (+PosEmb, 4-Head, GELU)   -> Val Loss: {enh_val_losses[-1]:.4f} | Perplexity: {enh_ppl:.2f}\n\n",
]

for role_prompt in ["ROMEO:\n", "HAMLET:\n", "KING:\n"]:
    set_seed(42)
    rp_ids = torch.tensor([[c2i[c] for c in role_prompt]], dtype=torch.long, device=device)
    out_enh = enh_gpt.generate(rp_ids, max_new_tokens=260, temperature=0.75, top_k=20)[0].tolist()
    txt_enh = "".join([i2c[i] for i in out_enh])
    q7_showcase.append(f"--- [Enhanced GPT | T=0.75, top_k=20] Prompt: {role_prompt.strip()} ---\n")
    q7_showcase.append(txt_enh + "\n\n")

set_seed(42)
rp_base = torch.tensor([[c2i[c] for c in "ROMEO:\n"]], dtype=torch.long, device=device)
txt_base = "".join([i2c[i] for i in base_gpt.generate(rp_base, max_new_tokens=220)[0].tolist()])
q7_showcase.append("--- [CS188 Baseline GPT (No PosEmb) | Unfiltered Multinomial] Prompt: ROMEO: ---\n")
q7_showcase.append(txt_base + "\n")

with open(os.path.join(CHART_DIR, "q7_chargpt_generation.txt"), "w", encoding="utf-8") as f:
    f.writelines(q7_showcase)

ext_metrics["ablation_4"] = {
    "steps": enh_val_steps,
    "baseline_val_losses": base_val_losses,
    "enhanced_val_losses": enh_val_losses,
    "baseline_final_loss": base_val_losses[-1],
    "enhanced_final_loss": enh_val_losses[-1],
    "baseline_perplexity": base_ppl,
    "enhanced_perplexity": enh_ppl,
    "baseline_params": count_parameters(base_gpt),
    "enhanced_params": count_parameters(enh_gpt),
    "temperatures": temps,
    "distinct_3gram_pct": distinct_3grams,
    "train_sec_enhanced": round(t_enh_gpt, 2),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.3))
ax1.plot(base_val_steps, base_val_losses, "s--", color="#e76f51", linewidth=2.3,
         label=f"CS188 Baseline GPT (No PosEmb, 1-Head)\nFinal Val Loss = {base_val_losses[-1]:.3f} (PPL = {base_ppl:.2f})")
ax1.plot(enh_val_steps, enh_val_losses, "o-", color="#1d3557", linewidth=2.5,
         label=f"Enhanced GPT (+PosEmb, 4-Head, Pre-LN, GELU)\nFinal Val Loss = {enh_val_losses[-1]:.3f} (PPL = {enh_ppl:.2f})")
ax1.set_xlabel("Training Iteration (Batch Size = 128, Context = 64)", fontsize=11)
ax1.set_ylabel("Validation Cross-Entropy Loss", fontsize=11)
ax1.set_title("A. Validation Loss Trajectory on Held-Out Shakespeare", fontsize=12, fontweight="bold")
ax1.legend(loc="upper right", fontsize=9.2)
ax1.grid(True, linestyle="--", alpha=0.45)

bars_t = ax2.bar([f"T = {t}" for t in temps], distinct_3grams, color=["#457b9d", "#2a9d8f", "#e9c46a", "#e76f51"], width=0.5)
for b, val in zip(bars_t, distinct_3grams):
    ax2.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=10)
ax2.set_ylim([0, max(distinct_3grams) + 12])
ax2.set_xlabel("Sampling Temperature (Top-k = 25)", fontsize=11)
ax2.set_ylabel("Distinct Character 3-Grams (%)", fontsize=11)
ax2.set_title("B. Diversity vs. Coherence Trade-Off across Temperatures", fontsize=12, fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.45)

plt.suptitle("Ablation Study 4: Transformer Architecture — Positional Encoding & Multi-Head Causal GPT",
             fontsize=13.5, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "ablation_4_gpt_architecture.png"), dpi=220, bbox_inches="tight")
plt.close()

with open(os.path.join(CHART_DIR, "extension_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(ext_metrics, f, indent=2, ensure_ascii=False)

print("\n[HOÀN TẤT] Đã lưu toàn bộ 4 biểu đồ Ablation Study & extension_metrics.json!")
