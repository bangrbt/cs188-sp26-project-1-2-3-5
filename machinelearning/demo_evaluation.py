import json
import os
import random
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, r2_score, f1_score

import models
import losses
import train
import backend
from chargpt import CharDataset
from gpt_model import Character_GPT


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

set_seed(42)
backend.use_graphics = False

print("=" * 75)
print("   CS188 PROJECT 5: ĐÁNH GIÁ ĐỊNH LƯỢNG NỀN TẢNG (Q1-Q7) & LƯU CHECKPOINTS")
print("=" * 75)

metrics_summary = {}

# ==============================================================================
# 1. QUESTION 1: PERCEPTRON
# ==============================================================================
print("\n[Q1] Huấn luyện & đánh giá Binary Perceptron...")
set_seed(42)
p_model = models.PerceptronModel(3)
p_dataset = backend.PerceptronDataset(p_model)

t0 = time.time()
train.train_perceptron(p_model, p_dataset)
p_time = time.time() - t0

weights = p_model.get_weights().data.flatten().cpu().numpy()
p_acc = float(np.mean(np.where(np.dot(p_dataset.x, weights) >= 0.0, 1.0, -1.0) == p_dataset.y.flatten()))
torch.save({"state_dict": p_model.state_dict(), "weights": weights.tolist()}, os.path.join(CKPT_DIR, "q1_perceptron.pt"))

metrics_summary["q1"] = {
    "accuracy": round(p_acc * 100, 2),
    "weights": [round(float(w), 4) for w in weights],
    "time_sec": round(p_time, 4),
}
print(f" -> Trọng số: {metrics_summary['q1']['weights']} | Accuracy: {p_acc*100:.2f}% | Thời gian: {p_time:.4f}s")

plt.figure(figsize=(8, 6))
pos = p_dataset.x[p_dataset.y.flatten() == 1.0]
neg = p_dataset.x[p_dataset.y.flatten() == -1.0]
plt.scatter(pos[:, 0], pos[:, 1], color="#d62728", marker="+", label="Class +1", s=55, alpha=0.85)
plt.scatter(neg[:, 0], neg[:, 1], color="#1f77b4", marker="_", label="Class -1", s=55, alpha=0.85)

x0_vals = np.linspace(-3, 3, 200)
if weights[1] != 0:
    x1_vals = (-weights[0] * x0_vals - weights[2]) / weights[1]
    sign1 = "+" if weights[1] >= 0 else "-"
    sign2 = "+" if weights[2] >= 0 else "-"
    eq_str = f"{weights[0]:.2f}x₀ {sign1} {abs(weights[1]):.2f}x₁ {sign2} {abs(weights[2]):.2f} = 0"
    plt.plot(x0_vals, x1_vals, "k-", linewidth=2.2, label=f"Decision Boundary\n({eq_str})")

plt.xlim([-3, 3])
plt.ylim([-3, 3])
plt.xlabel("Feature x₀", fontsize=11)
plt.ylabel("Feature x₁", fontsize=11)
plt.title("Question 1: Binary Perceptron Linear Decision Boundary (100% Convergence)", fontsize=12, fontweight="bold")
plt.legend(loc="upper right", framealpha=0.92)
plt.grid(True, linestyle="--", alpha=0.45)
plt.savefig(os.path.join(CHART_DIR, "q1_perceptron_boundary.png"), dpi=220, bbox_inches="tight")
plt.close()


# ==============================================================================
# 2. QUESTION 2: NON-LINEAR REGRESSION (SIN(X))
# ==============================================================================
print("\n[Q2] Huấn luyện & đánh giá Non-linear Regression sin(x)...")
set_seed(42)
reg_model = models.RegressionModel()
reg_dataset = backend.RegressionDataset(reg_model)

loader = DataLoader(reg_dataset, batch_size=20, shuffle=True)
optimizer = torch.optim.Adam(reg_model.parameters(), lr=0.005)

loss_history = []
t0 = time.time()
for epoch in range(250):
    for batch in loader:
        optimizer.zero_grad()
        loss = losses.regression_loss(reg_model(batch["x"]), batch["label"])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        full_loss = losses.regression_loss(
            reg_model(torch.tensor(reg_dataset.x, dtype=torch.float32)),
            torch.tensor(reg_dataset.y, dtype=torch.float32),
        ).item()
    loss_history.append(full_loss)
    if full_loss <= 0.0015 and epoch >= 80:
        break
reg_time = time.time() - t0

torch.save({"state_dict": reg_model.state_dict()}, os.path.join(CKPT_DIR, "q2_regression.pt"))

x_dense = np.linspace(-2 * np.pi, 2 * np.pi, 400).reshape(-1, 1)
with torch.no_grad():
    y_pred_dense = reg_model(torch.tensor(x_dense, dtype=torch.float32)).numpy()
    train_mse = losses.regression_loss(
        reg_model(torch.tensor(reg_dataset.x, dtype=torch.float32)),
        torch.tensor(reg_dataset.y, dtype=torch.float32),
    ).item()

y_true_dense = np.sin(x_dense)
dense_mse = float(np.mean((y_pred_dense - y_true_dense) ** 2))
dense_mae = float(np.mean(np.abs(y_pred_dense - y_true_dense)))
r2 = float(r2_score(y_true_dense, y_pred_dense))

metrics_summary["q2"] = {
    "epochs": len(loss_history),
    "train_mse": round(train_mse, 6),
    "dense_mse": round(dense_mse, 6),
    "mae": round(dense_mae, 6),
    "r2": round(r2, 5),
    "time_sec": round(reg_time, 3),
}
print(f" -> Train MSE: {train_mse:.6f} (<= 0.02) | R²: {r2:.5f} | Epochs: {len(loss_history)} | Thời gian: {reg_time:.3f}s")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
ax1.scatter(reg_dataset.x, reg_dataset.y, color="#8ecae6", s=24, alpha=0.75, label="Training Samples (N=200)")
ax1.plot(x_dense, y_true_dense, "g--", linewidth=2.2, label="Ground Truth sin(x)")
ax1.plot(x_dense, y_pred_dense, color="#d62828", linewidth=2.4, label=f"MLP Prediction (R²={r2:.4f})")
ax1.fill_between(
    x_dense.flatten(),
    y_true_dense.flatten(),
    y_pred_dense.flatten(),
    color="#d62828",
    alpha=0.15,
    label=f"|Error| Band (MAE={dense_mae:.4f})",
)
ax1.set_title("Function Approximation on [-2π, 2π]", fontsize=12, fontweight="bold")
ax1.set_xlabel("x (radians)", fontsize=11)
ax1.set_ylabel("y", fontsize=11)
ax1.legend(loc="lower left", fontsize=9.5)
ax1.grid(True, linestyle="--", alpha=0.45)

ax2.plot(range(1, len(loss_history) + 1), loss_history, color="#1d3557", linewidth=2.2, label="Dataset MSE Loss")
ax2.axhline(y=0.02, color="#e63946", linestyle="--", linewidth=1.8, label="CS188 Pass Threshold (0.02)")
ax2.set_yscale("log")
ax2.set_title("Training Loss Convergence (Log Scale)", fontsize=12, fontweight="bold")
ax2.set_xlabel("Epoch", fontsize=11)
ax2.set_ylabel("MSE Loss (log scale)", fontsize=11)
ax2.legend(loc="upper right", fontsize=9.5)
ax2.grid(True, which="both", linestyle="--", alpha=0.45)

plt.suptitle("Question 2: Non-Linear Regression with 3-Layer MLP (1 → 128 → 128 → 1)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "q2_regression_fitting.png"), dpi=220, bbox_inches="tight")
plt.close()


# ==============================================================================
# 3. QUESTION 3: HANDWRITTEN DIGIT CLASSIFICATION (MNIST MLP)
# ==============================================================================
print("\n[Q3] Huấn luyện & đánh giá Digit Classification (MNIST MLP)...")
set_seed(42)
digit_model = models.DigitClassificationModel()
digit_dataset = backend.DigitClassificationDataset(digit_model)

t0 = time.time()
train.train_digitclassifier(digit_model, digit_dataset)
digit_time = time.time() - t0

torch.save({"state_dict": digit_model.state_dict()}, os.path.join(CKPT_DIR, "q3_mlp_mnist.pt"))

digit_model.eval()
with torch.no_grad():
    dev_acc = float(digit_dataset.get_validation_accuracy())
    test_logits = digit_model(torch.tensor(digit_dataset.test_images, dtype=torch.float32))
    probs = torch.softmax(test_logits, dim=-1).numpy()
    preds = np.argmax(probs, axis=1)

y_test = digit_dataset.test_labels
test_acc = float(np.mean(preds == y_test))
macro_f1 = float(f1_score(y_test, preds, average="macro"))

metrics_summary["q3"] = {
    "val_acc": round(dev_acc * 100, 2),
    "test_acc": round(test_acc * 100, 2),
    "macro_f1": round(macro_f1 * 100, 2),
    "params": sum(p.numel() for p in digit_model.parameters()),
    "time_sec": round(digit_time, 2),
}
print(f" -> Val Acc: {dev_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}% (>= 97%) | Macro-F1: {macro_f1*100:.2f}% | Thời gian: {digit_time:.2f}s")

cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(8.2, 7))
plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
plt.title(f"Question 3: MNIST Test Confusion Matrix (Acc = {test_acc*100:.2f}%, N=5,000)", fontsize=12.5, fontweight="bold")
plt.colorbar(fraction=0.046, pad=0.04)
ticks = np.arange(10)
plt.xticks(ticks, ticks)
plt.yticks(ticks, ticks)
plt.xlabel("Predicted Digit", fontsize=11)
plt.ylabel("True Digit", fontsize=11)
thresh = cm.max() / 2.0
for i in range(10):
    for j in range(10):
        plt.text(j, i, f"{cm[i, j]:d}", ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black", fontsize=9.5)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "q3_mnist_confusion_matrix.png"), dpi=220, bbox_inches="tight")
plt.close()

# 8 correct diverse digits + 4 misclassified cases for Error Analysis
correct_idxs = np.where(preds == y_test)[0]
wrong_idxs = np.where(preds != y_test)[0]
rng = np.random.RandomState(42)
chosen_correct = []
for d in range(8):
    cands = correct_idxs[y_test[correct_idxs] == d]
    chosen_correct.append(int(cands[0]))
chosen_wrong = [int(i) for i in wrong_idxs[:4]]
panel_indices = chosen_correct + chosen_wrong

plt.figure(figsize=(12, 8.2))
for plot_i, sample_idx in enumerate(panel_indices):
    img = digit_dataset.test_images[sample_idx].reshape(28, 28)
    t_lbl = y_test[sample_idx]
    p_lbl = preds[sample_idx]
    conf = probs[sample_idx, p_lbl]
    plt.subplot(3, 4, plot_i + 1)
    plt.imshow(img, cmap="gray")
    is_ok = t_lbl == p_lbl
    tag = "CORRECT" if is_ok else "ERROR CASE"
    plt.title(
        f"[{tag}] True: {t_lbl} → Pred: {p_lbl}\nConfidence: {conf*100:.1f}%",
        color="#1b7837" if is_ok else "#c51b7d",
        fontsize=9.5,
        fontweight="bold",
    )
    plt.axis("off")

plt.suptitle("Question 3: MNIST Test Predictions (Top 2 Rows: Correct | Bottom Row: Error Analysis Cases)",
             fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "q3_mnist_sample_predictions.png"), dpi=220, bbox_inches="tight")
plt.close()


# ==============================================================================
# 4. QUESTION 4: LANGUAGE IDENTIFICATION (RNN)
# ==============================================================================
print("\n[Q4] Huấn luyện & đánh giá Language Identification (Vanilla RNN)...")
set_seed(42)
lang_model = models.LanguageIDModel()
lang_dataset = backend.LanguageIDDataset(lang_model)

t0 = time.time()
train.train_languageid(lang_model, lang_dataset)
lang_time = time.time() - t0

torch.save(
    {
        "state_dict": lang_model.state_dict(),
        "chars": [str(c) for c in lang_dataset.chars],
        "languages": list(lang_model.languages),
    },
    os.path.join(CKPT_DIR, "q4_rnn_langid.pt"),
)

_, dev_preds, dev_trues = lang_dataset._predict("dev")
_, test_preds, test_trues = lang_dataset._predict("test")
dev_preds = np.array([int(x) for x in dev_preds])
test_preds = np.array([int(x) for x in test_preds])

lang_dev_acc = float(np.mean(dev_preds == dev_trues))
lang_test_acc = float(np.mean(test_preds == test_trues))
lang_f1 = float(f1_score(test_trues, test_preds, average="macro"))

metrics_summary["q4"] = {
    "dev_acc": round(lang_dev_acc * 100, 2),
    "test_acc": round(lang_test_acc * 100, 2),
    "macro_f1": round(lang_f1 * 100, 2),
    "params": sum(p.numel() for p in lang_model.parameters()),
    "time_sec": round(lang_time, 2),
}
print(f" -> Dev Acc: {lang_dev_acc*100:.2f}% | Test Acc: {lang_test_acc*100:.2f}% (>= 81%) | Macro-F1: {lang_f1*100:.2f}% | Thời gian: {lang_time:.2f}s")

lang_names = lang_model.languages
cm_lang = confusion_matrix(test_trues, test_preds)
plt.figure(figsize=(8, 6.8))
plt.imshow(cm_lang, interpolation="nearest", cmap=plt.cm.Greens)
plt.title(f"Question 4: Language ID Test Confusion Matrix (Acc = {lang_test_acc*100:.2f}%)", fontsize=12.5, fontweight="bold")
plt.colorbar(fraction=0.046, pad=0.04)
ticks = np.arange(len(lang_names))
plt.xticks(ticks, lang_names, rotation=25)
plt.yticks(ticks, lang_names)
plt.xlabel("Predicted Language", fontsize=11)
plt.ylabel("True Language", fontsize=11)
thresh = cm_lang.max() / 2.0
for i in range(len(lang_names)):
    for j in range(len(lang_names)):
        plt.text(j, i, f"{cm_lang[i, j]:d}", ha="center", va="center",
                 color="white" if cm_lang[i, j] > thresh else "black", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "q4_language_confusion_matrix.png"), dpi=220, bbox_inches="tight")
plt.close()

# Representative words (length >= 6) from test set for each language
demo_results = []
for lang_id in range(len(lang_names)):
    candidates = np.nonzero(lang_dataset.test_y == lang_id)[0]
    chosen_idx = int(candidates[0])
    for c_idx in candidates:
        chars_valid = [lang_dataset.chars[c] for c in lang_dataset.test_x[c_idx] if c != -1]
        if len(chars_valid) >= 6:
            chosen_idx = int(c_idx)
            break
    word_chars = [c for c in lang_dataset.test_x[chosen_idx] if c != -1]
    word_str = "".join([lang_dataset.chars[c] for c in word_chars])
    eye = np.eye(len(lang_dataset.chars), dtype=np.float32)
    xs_unpadded = torch.tensor(np.array([eye[[c]] for c in word_chars]), dtype=torch.float32)
    with torch.no_grad():
        logits = lang_model(xs_unpadded)
        prob_dist = torch.softmax(logits, dim=-1).squeeze().numpy()
    pred_lang = lang_names[int(np.argmax(prob_dist))]
    demo_results.append((word_str, lang_names[lang_id], pred_lang, prob_dist))

fig, axes = plt.subplots(len(demo_results), 1, figsize=(10, 9.5))
for idx, (word, exp, pred, p_dist) in enumerate(demo_results):
    ax = axes[idx]
    bars = ax.bar(lang_names, p_dist * 100, color="#457b9d", alpha=0.8)
    top_i = int(np.argmax(p_dist))
    bars[top_i].set_color("#2a9d8f" if pred == exp else "#e76f51")
    for b_i, b in enumerate(bars):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{p_dist[b_i]*100:.1f}%",
                ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim([0, 114])
    ax.set_ylabel("Prob (%)", fontsize=9)
    ax.set_title(f"Word: '{word}'  |  True: {exp}  |  Predicted: {pred} ({p_dist[top_i]*100:.1f}%)",
                 fontsize=10.5, fontweight="bold", loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.45)

plt.suptitle("Question 4: Word-Level Language Probability Distributions (Test Set)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "q4_word_demo_prediction.png"), dpi=220, bbox_inches="tight")
plt.close()


# ==============================================================================
# 5. QUESTION 5: 2D CONVOLUTION & CNN
# ==============================================================================
print("\n[Q5] Huấn luyện & đánh giá Custom 2D Convolution CNN...")
set_seed(42)
cnn_model = models.DigitConvolutionalModel()
cnn_dataset = backend.DigitClassificationDataset2(cnn_model)

t0 = time.time()
train.Train_DigitConvolution(cnn_model, cnn_dataset)
cnn_time = time.time() - t0

torch.save({"state_dict": cnn_model.state_dict()}, os.path.join(CKPT_DIR, "q5_cnn_subset.pt"))

cnn_model.eval()
with torch.no_grad():
    cnn_logits = cnn_model(torch.tensor(cnn_dataset.test_images, dtype=torch.float32))
    cnn_preds = np.argmax(cnn_logits.numpy(), axis=1)
cnn_acc = float(np.mean(cnn_preds == cnn_dataset.test_labels))

metrics_summary["q5"] = {
    "test_acc": round(cnn_acc * 100, 2),
    "params": sum(p.numel() for p in cnn_model.parameters()),
    "time_sec": round(cnn_time, 2),
}
print(f" -> CNN Subset Test Acc: {cnn_acc*100:.2f}% (>= 80%) | Thời gian: {cnn_time:.2f}s")

sample_img = cnn_dataset.test_images[0].reshape(28, 28)
kernel = cnn_model.convolution_weights.data.cpu().numpy()
raw_conv = models.Convolve(
    torch.tensor(sample_img, dtype=torch.float32),
    cnn_model.convolution_weights.data,
).detach().numpy()
relu_conv = np.maximum(raw_conv, 0.0)

fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(15.5, 4.2))
ax1.imshow(sample_img, cmap="gray")
ax1.set_title(f"1. Input Image (28×28)\nDigit Label: {cnn_dataset.test_labels[0]}", fontsize=10.5, fontweight="bold")
ax1.axis("off")

im2 = ax2.imshow(kernel, cmap="coolwarm")
ax2.set_title("2. Learned 3×3 Kernel\n(Exact Parameter Values)", fontsize=10.5, fontweight="bold")
k_mid = (kernel.max() + kernel.min()) / 2.0
k_span = float(kernel.max() - kernel.min())
for i in range(3):
    for j in range(3):
        ax2.text(j, i, f"{kernel[i, j]:.4f}", ha="center", va="center", fontsize=8.5, fontweight="bold",
                 color="white" if abs(kernel[i, j] - k_mid) > (k_span * 0.35 + 1e-6) else "black")
ax2.set_xticks([0, 1, 2])
ax2.set_yticks([0, 1, 2])
plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

im3 = ax3.imshow(raw_conv, cmap="viridis")
ax3.set_title("3. Valid 2D Convolve (26×26)\nLocal Receptive Field Sum", fontsize=10.5, fontweight="bold")
ax3.axis("off")
plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

im4 = ax4.imshow(relu_conv - sample_img[1:-1, 1:-1], cmap="magma")
ax4.set_title("4. Spatial Response Diff\n(Smoothed Stroke Halo)", fontsize=10.5, fontweight="bold")
ax4.axis("off")
plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)

plt.suptitle("Question 5: Custom 2D Convolution Operation & Spatial Feature Extraction", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "q5_cnn_feature_maps.png"), dpi=220, bbox_inches="tight")
plt.close()


# ==============================================================================
# 6. QUESTION 6: SCALED DOT-PRODUCT CAUSAL ATTENTION
# ==============================================================================
print("\n[Q6] Kiểm chứng & trực quan hóa Scaled Dot-Product Causal Attention...")
set_seed(42)
tokens_demo = ["R", "O", "M", "E", "O", ":", " ", "O"]
T = len(tokens_demo)
layer_size = 16
att_block = models.Attention(layer_size=layer_size, block_size=16)
seq_input = torch.randn(1, T, layer_size)

with torch.no_grad():
    Q = att_block.q_layer(seq_input)
    K = att_block.k_layer(seq_input)
    V = att_block.v_layer(seq_input)
    raw_scores = torch.matmul(Q, torch.movedim(K, 1, 2)) / (layer_size ** 0.5)
    masked_scores = raw_scores.masked_fill(att_block.mask[:, :, :T, :T] == 0, float("-inf"))[0]
    att_weights = torch.softmax(masked_scores, dim=-1)[0].numpy()
    out_att = att_block(seq_input)
    row_sums_err = float(np.max(np.abs(att_weights.sum(axis=-1) - 1.0)))
    upper_tri_sum = float(np.sum(np.triu(att_weights, k=1)))

metrics_summary["q6"] = {
    "max_row_sum_error": row_sums_err,
    "upper_triangle_leakage": upper_tri_sum,
}
print(f" -> Max Row-Sum Error: {row_sums_err:.2e} | Future Leakage (Upper Tri): {upper_tri_sum:.2e}")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.8))
im1 = ax1.imshow(raw_scores[0].numpy(), cmap="magma")
ax1.set_title("1. Scaled Scores (Q·Kᵀ / √dₖ)\nUnmasked Pairwise Similarity", fontsize=10.5, fontweight="bold")
ax1.set_xticks(range(T), tokens_demo)
ax1.set_yticks(range(T), tokens_demo)
ax1.set_xlabel("Key Token")
ax1.set_ylabel("Query Token")
plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

masked_disp = masked_scores[0].clone()
masked_disp[masked_disp == float("-inf")] = -6.0
im2 = ax2.imshow(masked_disp.numpy(), cmap="coolwarm")
ax2.set_title("2. Causal Masking Applied\n(Future Positions j > i → -∞)", fontsize=10.5, fontweight="bold")
ax2.set_xticks(range(T), tokens_demo)
ax2.set_yticks(range(T), tokens_demo)
ax2.set_xlabel("Key Token")
ax2.set_ylabel("Query Token")
plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

im3 = ax3.imshow(att_weights, cmap="YlGnBu", vmin=0.0, vmax=1.0)
ax3.set_title("3. Softmax Attention Matrix\n(Row Sum = 1.0, Strictly Lower-Triangular)", fontsize=10.5, fontweight="bold")
ax3.set_xticks(range(T), tokens_demo)
ax3.set_yticks(range(T), tokens_demo)
ax3.set_xlabel("Attended Key Token")
ax3.set_ylabel("Current Query Token")
for i in range(T):
    for j in range(T):
        if j <= i:
            ax3.text(j, i, f"{att_weights[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                     color="white" if att_weights[i, j] > 0.55 else "black")
plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

plt.suptitle("Question 6: Scaled Dot-Product Self-Attention with Causal Masking", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "q6_attention_heatmap.png"), dpi=220, bbox_inches="tight")
plt.close()


# ==============================================================================
# 7. QUESTION 7: BASELINE CHARACTER-GPT ON FULL SHAKESPEARE VOCABULARY
# ==============================================================================
print("\n[Q7] Huấn luyện Baseline Character-GPT trên toàn bộ bảng ký tự Shakespeare (1.11 MB)...")
set_seed(42)
input_path = os.path.join(os.path.dirname(__file__), "input.txt")
with open(input_path, "r", encoding="utf-8") as f:
    full_shakespeare = f.read()

gpt_dataset = CharDataset(full_shakespeare)
# Note: models.Attention uses CPU mask buffer cleanly or moves with .to(device)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpt_model = Character_GPT(
    block_size=gpt_dataset.block_size,
    n_embd=96,
    n_layer=3,
    vocab_size=gpt_dataset.vocab_size,
).to(device)
gpt_opt = torch.optim.Adam(gpt_model.parameters(), lr=1e-3)

# Fast vectorized batch sampling across full 1.11 MB Shakespeare text
encoded_all = torch.tensor([gpt_dataset.char2index[ch] for ch in full_shakespeare], dtype=torch.long, device=device)
B_gpt, T_gpt = 128, gpt_dataset.block_size
gpt_losses = []
t0 = time.time()
for step in range(800):
    ix = torch.randint(0, len(encoded_all) - T_gpt - 1, (B_gpt,), device=device)
    bx = torch.stack([encoded_all[i : i + T_gpt] for i in ix])
    by = torch.stack([encoded_all[i + 1 : i + T_gpt + 1] for i in ix])
    loss = gpt_model.get_loss(bx, by)
    gpt_opt.zero_grad(set_to_none=True)
    loss.backward()
    gpt_opt.step()
    gpt_losses.append(float(loss.item()))
gpt_time = time.time() - t0

gpt_model_cpu = gpt_model.cpu()
torch.save(
    {
        "state_dict": gpt_model_cpu.state_dict(),
        "chars": sorted(list(set(full_shakespeare))),
        "block_size": gpt_dataset.block_size,
        "n_embd": 96,
        "n_layer": 3,
    },
    os.path.join(CKPT_DIR, "q7_baseline_gpt.pt"),
)

metrics_summary["q7_baseline"] = {
    "vocab_size": gpt_dataset.vocab_size,
    "corpus_chars": len(full_shakespeare),
    "initial_loss": round(gpt_losses[0], 4),
    "final_loss": round(gpt_losses[-1], 4),
    "time_sec": round(gpt_time, 2),
}
print(f" -> Vocab: {gpt_dataset.vocab_size} ký tự | Loss: {gpt_losses[0]:.4f} → {gpt_losses[-1]:.4f} | Thời gian: {gpt_time:.2f}s")

prompts = ["ROMEO:\n", "HAMLET:\n", "KING:\n"]
gen_lines = [
    "=== DEMO SINH VĂN BẢN SHAKESPEARE: CS188 BASELINE CHARACTER-GPT (Q7) ===\n",
    f"Corpus Size: {len(full_shakespeare):,} characters | Vocab Size: {gpt_dataset.vocab_size} unique characters\n",
    f"Initial Loss: {gpt_losses[0]:.4f} -> Final Loss (800 steps, block_size=10): {gpt_losses[-1]:.4f}\n\n",
]
for p in prompts:
    idx_in = torch.tensor([[gpt_dataset.char2index[c] for c in p]], dtype=torch.long)
    out_idx = gpt_model_cpu.generate(idx_in, max_new_tokens=180)[0].tolist()
    text_out = "".join([gpt_dataset.index2char[i] for i in out_idx])
    gen_lines.append(f"--- Prompt: {repr(p)} ---\n{text_out}\n\n")

with open(os.path.join(CHART_DIR, "q7_chargpt_generation.txt"), "w", encoding="utf-8") as f:
    f.writelines(gen_lines)

with open(os.path.join(CHART_DIR, "baseline_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics_summary, f, indent=2, ensure_ascii=False)

print("\n[HOÀN TẤT] Đã lưu toàn bộ checkpoints nền tảng vào:", CKPT_DIR)
print("[HOÀN TẤT] Đã xuất toàn bộ biểu đồ Q1-Q7 & baseline_metrics.json vào:", CHART_DIR)
