"""
CS 188 Project 5 — Visual Neural Architecture Explorer (Poster-Style Interactive UI)
====================================================================================
Precision-aligned schematic interface covering ALL 6/7 components of CS 188 Project 5:
  - Pixel-synced horizontal dashed connectors (y1 === y2 guaranteed at every resolution)
  - Pill-badged weight labels with zero line-text intersections
  - Dynamic cascading feature maps with interactive z-index focus
  - Real PyTorch backend (`models.py`, `gpt_model.py`, and `./checkpoints/*.pt`)
"""

import json
import math
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.join(ROOT_DIR, "machinelearning")
CKPT_DIR = os.path.join(ROOT_DIR, "checkpoints")
sys.path.insert(0, ML_DIR)

import numpy as np
import torch
import torch.nn.functional as F

import models
import backend
from extensions_models import DeepMNISTCNN, BiGRULanguageID, EnhancedCharGPT

backend.use_graphics = False
print("Đang nạp các mô hình PyTorch của Project 5 từ ./checkpoints/ ...")

# --- Q1: Perceptron ---
p_ckpt = torch.load(os.path.join(CKPT_DIR, "q1_perceptron.pt"), map_location="cpu", weights_only=False)
q1_model = models.PerceptronModel(3)
q1_model.load_state_dict(p_ckpt["state_dict"])
np_rng = np.random.RandomState(42)
q1_pts_x = np.hstack([np_rng.randn(140, 2), np.ones((140, 1))]).astype(np.float32)
q1_pts_y = np.where(q1_pts_x[:, 0] + 2 * q1_pts_x[:, 1] - 1 >= 0, 1, -1)

# --- Q2: Non-linear Regression ---
q2_model = models.RegressionModel()
q2_model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "q2_regression.pt"), map_location="cpu", weights_only=False)["state_dict"])
q2_model.eval()
q2_grid_x = np.linspace(-2 * np.pi, 2 * np.pi, 180).astype(np.float32)
with torch.no_grad():
    q2_grid_pred = q2_model(torch.from_numpy(q2_grid_x[:, None])).squeeze(-1).numpy().round(4).tolist()
q2_grid_true = np.sin(q2_grid_x).round(4).tolist()

# --- Q3: Digit Classification MLP ---
q3_model = models.DigitClassificationModel()
q3_model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "q3_mlp_mnist.pt"), map_location="cpu", weights_only=False)["state_dict"])
q3_model.eval()

# --- Q4: Language Identification RNN ---
q4_ckpt = torch.load(os.path.join(CKPT_DIR, "q4_rnn_langid.pt"), map_location="cpu", weights_only=False)
LANG_CHARS = q4_ckpt["chars"]
LANG_C2I = {c: i for i, c in enumerate(LANG_CHARS)}
LANG_NAMES = q4_ckpt["languages"]
q4_model = models.LanguageIDModel()
q4_model.load_state_dict(q4_ckpt["state_dict"])
q4_model.eval()

bigru_model = BiGRULanguageID(num_chars=len(LANG_CHARS))
bigru_model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "ext_bigru_langid.pt"), map_location="cpu", weights_only=False)["state_dict"])
bigru_model.eval()

# --- Q5: Convolutional Neural Networks ---
q5_model = models.DigitConvolutionalModel()
q5_model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "q5_cnn_subset.pt"), map_location="cpu", weights_only=False)["state_dict"])
q5_model.eval()

deep_cnn = DeepMNISTCNN()
deep_cnn.load_state_dict(torch.load(os.path.join(CKPT_DIR, "ext_deep_cnn_mnist.pt"), map_location="cpu", weights_only=False)["state_dict"])
deep_cnn.eval()

# --- Q6 & Q7: Attention & Character-GPT ---
gpt_ckpt = torch.load(os.path.join(CKPT_DIR, "ext_enhanced_gpt.pt"), map_location="cpu", weights_only=False)
GPT_CHARS = gpt_ckpt["chars"]
GPT_C2I = {c: i for i, c in enumerate(GPT_CHARS)}
GPT_I2C = {i: c for i, c in enumerate(GPT_CHARS)}

enh_gpt = EnhancedCharGPT(
    vocab_size=gpt_ckpt["vocab_size"],
    block_size=gpt_ckpt["block_size"],
    n_embd=gpt_ckpt["n_embd"],
    n_head=gpt_ckpt["n_head"],
    n_layer=gpt_ckpt["n_layer"],
    dropout=0.0,
)
enh_gpt.load_state_dict(gpt_ckpt["state_dict"])
enh_gpt.eval()

# Sample MNIST test digits (0..9)
mnist_npz = np.load(os.path.join(ML_DIR, "data", "mnist.npz"))
SAMPLE_DIGITS = {}
for digit in range(10):
    idx = int(np.where(mnist_npz["test_labels"] == digit)[0][0])
    SAMPLE_DIGITS[str(digit)] = mnist_npz["test_images"][idx].round(4).tolist()

PRESET_KERNELS = {
    "sobel_x": [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
    "sobel_y": [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
    "laplacian": [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
    "q5_learned": q5_model.convolution_weights.detach().numpy().round(4).tolist(),
}


def pool_groups(vec_1d: np.ndarray, k: int) -> list[float]:
    chunks = np.array_split(np.abs(vec_1d), k)
    vals = np.array([float(np.mean(c)) for c in chunks], dtype=np.float32)
    mx = float(np.max(vals))
    if mx > 1e-6:
        vals = vals / mx
    return vals.round(4).tolist()


INIT_DATA = {
    "samples": SAMPLE_DIGITS,
    "q1_points": {
        "x0": q1_pts_x[:, 0].round(3).tolist(),
        "x1": q1_pts_x[:, 1].round(3).tolist(),
        "y": q1_pts_y.tolist(),
        "w": q1_model.get_weights().detach().flatten().numpy().round(4).tolist(),
    },
    "q2_curve": {
        "x": q2_grid_x.round(4).tolist(),
        "y_true": q2_grid_true,
        "y_pred": q2_grid_pred,
    },
    "languages": LANG_NAMES,
}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>CS 188 Project 5 — Visual Neural Architecture Explorer</title>
<style>
  :root {
    --poster-bg: #dde1e7;
    --card-bg: #ffffff;
    --ink: #111827;
    --border: #1f2937;
    --muted: #4b5563;
    --grid-bg: #dbe4f3;
    --grid-line: #94a3b8;
    --red: #dc2626;
    --blue: #2563eb;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', Inter, Arial, sans-serif; }
  body { margin: 0; background: #cbd5e1; color: var(--ink); padding: 16px; }
  .poster-shell {
    max-width: 1180px; margin: 0 auto; background: var(--poster-bg);
    border: 2px solid var(--border); border-radius: 6px; padding: 18px 22px 24px;
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.18);
  }
  .top-nav {
    display: flex; flex-wrap: wrap; gap: 6px; justify-content: center;
    margin-bottom: 12px; padding-bottom: 12px; border-bottom: 1.5px solid #b6beca;
  }
  .q-tab {
    background: #ffffff; color: var(--ink); border: 1.5px solid var(--border);
    padding: 6px 13px; border-radius: 4px; font-size: 0.84rem; font-weight: 700;
    cursor: pointer; transition: 0.12s;
  }
  .q-tab:hover { background: #eff6ff; }
  .q-tab.active { background: var(--ink); color: #ffffff; }
  .poster-title {
    text-align: center; font-size: 2.02rem; font-weight: 800; margin: 4px 0 4px;
    letter-spacing: -0.02em; color: #0f172a;
  }
  .poster-subtitle {
    text-align: center; font-size: 0.9rem; color: var(--muted); margin-bottom: 14px;
  }
  .toolbar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between;
    background: #eef2f6; border: 1.5px solid var(--border); padding: 8px 12px; margin-bottom: 14px;
  }
  .btn {
    background: var(--ink); color: #fff; border: 1.5px solid var(--border);
    padding: 5px 11px; font-size: 0.82rem; font-weight: 700; cursor: pointer; border-radius: 3px;
  }
  .btn.light { background: #fff; color: var(--ink); }
  .btn.light:hover { background: #f1f5f9; }
  .btn.red { background: var(--red); border-color: #991b1b; }
  select, input[type="text"] {
    border: 1.5px solid var(--border); padding: 5px 8px; font-size: 0.84rem; background: #fff; border-radius: 3px;
  }
  .box {
    background: var(--card-bg); border: 1.8px solid var(--border); padding: 14px 16px;
    position: relative; display: flex; flex-direction: column;
  }
  .box-title {
    text-align: center; font-size: 1.16rem; font-weight: 800; margin: 0 0 12px; color: #111827;
  }
  .box-footer {
    margin-top: auto; padding-top: 8px; border-top: 1px dashed #cbd5e1;
    text-align: center; font-size: 0.76rem; color: var(--muted); line-height: 1.4;
    min-height: 38px; display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 4px;
  }
  .view-section { display: none; }
  .view-section.active { display: block; }

  /* Q5 Exact Poster Grid */
  .cnn-row-top { position: relative; display: grid; grid-template-columns: 1fr 1.48fr; gap: 20px; margin-bottom: 16px; }
  .cnn-row-mid { display: grid; grid-template-columns: 1fr 1.05fr; gap: 20px; margin-bottom: 16px; }
  .cnn-row-bot { position: relative; display: grid; grid-template-columns: 1.52fr 1fr; gap: 24px; align-items: stretch; }
  .overlay-svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 20; }

  /* Kernel 3x3 Table */
  .kernel-wrap { display: flex; flex-direction: column; align-items: center; z-index: 15; }
  .kernel-grid { display: grid; grid-template-columns: repeat(3, 40px); grid-template-rows: repeat(3, 40px); border: 1.8px solid var(--border); background: #fff; }
  .k-cell {
    display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 0.82rem;
    border: 1px solid #1f2937; color: #fff;
  }
  .formula {
    text-align: center; font-family: 'Cambria Math', 'Times New Roman', serif;
    font-size: 1.12rem; font-style: italic; margin-top: 10px; color: #111827;
  }
  .formula-live {
    text-align: center; font-family: Consolas, monospace; font-size: 0.8rem; color: #334155;
    background: #f1f5f9; border: 1px solid #cbd5e1; padding: 5px 10px; margin-top: 6px; border-radius: 4px;
  }

  /* Cascading Feature Maps (No overlapping text!) */
  .fmap-stack { position: relative; height: 168px; width: 410px; max-width: 100%; margin: 4px auto 8px; }
  .fmap-card {
    position: absolute; width: 120px; height: 120px; border: 1.8px solid var(--border);
    background: #cbd5e1; box-shadow: -4px 4px 10px rgba(0,0,0,0.12); cursor: pointer; transition: transform 0.16s, box-shadow 0.16s;
  }
  .fmap-card:hover, .fmap-card.focused {
    transform: translateY(-6px) scale(1.04); z-index: 28 !important;
    box-shadow: 0 8px 18px rgba(37, 99, 235, 0.28); border-color: var(--blue);
  }
  .fmap-badge {
    position: absolute; top: 3px; left: 3px; background: rgba(17, 24, 39, 0.82); color: #fff;
    font-size: 0.68rem; font-weight: 800; padding: 1px 5px; border-radius: 3px; pointer-events: none;
  }
  .fmap-legend {
    display: flex; flex-wrap: wrap; gap: 6px; justify-content: center; margin-top: 4px;
  }
  .fmap-pill {
    font-size: 0.73rem; font-weight: 700; padding: 3px 8px; border: 1.2px solid #94a3b8;
    border-radius: 999px; background: #f8fafc; cursor: pointer; color: #1e293b;
  }
  .fmap-pill:hover, .fmap-pill.active { background: #dbeafe; border-color: var(--blue); color: var(--blue); }

  /* Pooling 4x4 -> 2x2 */
  .pool-wrap { display: flex; align-items: center; justify-content: center; gap: 16px; margin: auto 0; padding: 6px 0; }
  .mat-col { display: flex; flex-direction: column; align-items: center; }
  .mat-hdr { font-size: 0.75rem; font-weight: 700; color: var(--muted); margin-bottom: 6px; min-height: 18px; }
  .mat-4x4 { display: grid; grid-template-columns: repeat(4, 36px); border: 1.8px solid var(--border); }
  .mat-2x2 { display: grid; grid-template-columns: repeat(2, 38px); border: 1.8px solid var(--border); }
  .m-cell {
    height: 36px; display: flex; align-items: center; justify-content: center;
    border: 1px solid #475569; font-weight: 700; font-size: 0.86rem; background: #f8fafc;
  }
  .m-cell.win { background: #fef08a; color: #991b1b; }

  /* Output Bars — Flex-synced vertically with FC SVG output nodes! */
  .bars-sync-list {
    flex: 1; display: flex; flex-direction: column; justify-content: space-between;
    padding: 30px 2px 18px 6px; min-height: 295px;
  }
  .out-row { display: grid; grid-template-columns: 52px 1fr 44px; align-items: center; gap: 8px; height: 22px; }
  .out-lbl { font-weight: 800; font-size: 0.85rem; color: #111827; white-space: nowrap; }
  .out-track { height: 14px; background: #cbd5e1; border: 1.4px solid var(--border); position: relative; }
  .out-fill { height: 100%; background: #2563eb; transition: width 0.18s; }
  .out-fill.top { background: #16a34a; }
  .out-pct { font-weight: 800; font-size: 0.83rem; text-align: right; }

  table.clean-tbl { width: 100%; border-collapse: collapse; font-size: 0.8rem; table-layout: fixed; }
  table.clean-tbl th, table.clean-tbl td {
    border: 1.2px solid var(--border); padding: 5px 4px; text-align: center; white-space: nowrap; overflow: hidden;
  }
  table.clean-tbl th { background: #e2e8f0; font-weight: 800; }
</style>
</head>
<body>
<div class="poster-shell">
  <!-- Navigation strictly matching CS 188 Project 5 Questions -->
  <div class="top-nav">
    <button class="q-tab" onclick="selectQuestion('q1')">Q1: Binary Perceptron (5đ)</button>
    <button class="q-tab" onclick="selectQuestion('q2')">Q2: Non-Linear Regression (5đ)</button>
    <button class="q-tab" onclick="selectQuestion('q3')">Q3: Digit Classification MLP (5đ)</button>
    <button class="q-tab" onclick="selectQuestion('q4')">Q4: Language ID RNN (5đ)</button>
    <button class="q-tab active" onclick="selectQuestion('q5')">Q5: Convolutional Neural Networks (3đ)</button>
    <button class="q-tab" onclick="selectQuestion('q67')">Q6 &amp; Q7: Causal Attention &amp; Character-GPT (2đ + Fun)</button>
  </div>

  <!-- ===================================================================== -->
  <!-- VIEW Q5 (DEFAULT): EXACT POSTER-STYLE CONVOLUTIONAL NEURAL NETWORKS   -->
  <!-- ===================================================================== -->
  <div class="view-section active" id="view-q5">
    <h1 class="poster-title">Convolutional Neural Networks</h1>
    <div class="poster-subtitle">CS 188 Project 5 — Question 5: 2D Spatial Convolution (<code>models.Convolve</code>) &amp; Handwritten Digit Classification</div>

    <div class="toolbar">
      <div style="display:flex; gap:5px; align-items:center; flex-wrap:wrap;">
        <span style="font-size:0.82rem; font-weight:700;">Mẫu MNIST:</span>
        <span id="q5DigitBtns" style="display:inline-flex; gap:4px;"></span>
        <button class="btn light" onclick="clearInputGrid()">Xóa để tự vẽ</button>
      </div>
      <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
        <label style="font-size:0.82rem; font-weight:700;">Bộ lọc K (3×3):</label>
        <select id="q5KernelSelect" onchange="refreshQ5Backend(false)">
          <option value="sobel_x">Edge Vertical [-1, 0, 1; -2, 0, 2; -1, 0, 1]</option>
          <option value="q5_learned">Q5 Trained Weights (models.py)</option>
          <option value="sobel_y">Edge Horizontal [-1, -2, -1; 0, 0, 0; 1, 2, 1]</option>
          <option value="laplacian">Outline Laplacian [0, -1, 0; -1, 4, -1; 0, -1, 0]</option>
        </select>
        <button class="btn red" id="q5PlayBtn" onclick="toggleQ5Scan()">⏸ Tạm dừng</button>
        <button class="btn light" onclick="stepQ5Scan()">⏭ 1 Bước</button>
        <button class="btn light" onclick="finishQ5Scan()">⚡ Quét xong ngay</button>
      </div>
    </div>

    <!-- TOP ROW: INPUT + CONVOLUTION WITH NON-INTERSECTING DASHED PROJECTION LINES -->
    <div class="cnn-row-top" id="cnnTopRow">
      <svg class="overlay-svg" id="cnnTopSvg"></svg>

      <!-- BOX 1: INPUT -->
      <div class="box">
        <div class="box-title">Input</div>
        <div style="flex:1; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:8px;">
          <canvas id="q5InputCanvas" width="252" height="252" style="border:1.8px solid #1f2937; cursor:crosshair;"></canvas>
          <div style="display:flex; gap:6px;">
            <button class="btn light" id="modeDrawBtn" onclick="setQ5InputMode('draw')"> Vẽ tay (ROI đứng yên)</button>
            <button class="btn light active" id="modeRoiBtn" onclick="setQ5InputMode('roi')" style="background:#dbeafe; border-color:#2563eb; color:#1d4ed8;"> Đặt vị trí ROI 3×3</button>
          </div>
        </div>
        <div class="box-footer" id="q5InputHint">
          Đang ở chế độ <b>Đặt ROI 3×3</b>: Nhấp lên ảnh để soi ô <code>(i, j)</code> (bấm <b>Xóa để tự vẽ</b> để vẽ chữ mới)
        </div>
      </div>

      <!-- BOX 2: CONVOLUTION -->
      <div class="box">
        <div class="box-title">Convolution</div>
        <div style="flex:1; display:flex; align-items:center; justify-content:center; gap:44px; padding:4px 8px;">
          <div class="kernel-wrap">
            <div class="kernel-grid" id="q5KernelGrid"></div>
            <div style="font-weight:900; font-size:1.05rem; margin-top:8px;">K</div>
          </div>
          <div>
            <canvas id="q5ConvCanvas" width="234" height="234" style="border:1.8px solid #1f2937; cursor:pointer; display:block;"></canvas>
          </div>
        </div>
        <div class="formula">
          S(i, j) = &sum;<sub>m=0</sub><sup>2</sup> &sum;<sub>n=0</sub><sup>2</sup> I(i + m, j + n) &middot; K(m, n)
        </div>
        <div class="formula-live" id="q5LiveCalc">S(0, 0) = 0.00</div>
      </div>
    </div>

    <!-- MIDDLE ROW: FEATURE MAPS + POOLING / FLATTEN -->
    <div class="cnn-row-mid">
      <!-- BOX 3: FEATURE MAPS -->
      <div class="box">
        <div class="box-title">Feature maps</div>
        <div class="fmap-stack" id="q5FmapStack">
          <div class="fmap-card" id="fcard0" style="left:22px; top:38px; z-index:11;" onclick="focusFmap(0)">
            <span class="fmap-badge">#1</span>
            <canvas id="fmap0" width="116" height="116" style="display:block;"></canvas>
          </div>
          <div class="fmap-card" id="fcard1" style="left:108px; top:26px; z-index:12;" onclick="focusFmap(1)">
            <span class="fmap-badge">#2</span>
            <canvas id="fmap1" width="116" height="116" style="display:block;"></canvas>
          </div>
          <div class="fmap-card" id="fcard2" style="left:194px; top:14px; z-index:13;" onclick="focusFmap(2)">
            <span class="fmap-badge">#3</span>
            <canvas id="fmap2" width="116" height="116" style="display:block;"></canvas>
          </div>
          <div class="fmap-card" id="fcard3" style="left:280px; top:2px; z-index:14;" onclick="focusFmap(3)">
            <span class="fmap-badge">#4</span>
            <canvas id="fmap3" width="116" height="116" style="display:block;"></canvas>
          </div>
        </div>
        <div class="fmap-legend" id="fmapLegend">
          <span class="fmap-pill" onclick="focusFmap(0)">#1 Convolve(I, K)</span>
          <span class="fmap-pill" onclick="focusFmap(1)">#2 ReLU(S)</span>
          <span class="fmap-pill" onclick="focusFmap(2)">#3 Horizontal Edge</span>
          <span class="fmap-pill active" onclick="focusFmap(3)">#4 Q5 Learned Filter</span>
        </div>
      </div>

      <!-- BOX 4: POOLING & FLATTEN -->
      <div class="box">
        <div class="box-title">Pooling &amp; Flatten</div>
        <div class="pool-wrap">
          <div class="mat-col">
            <div class="mat-hdr">Vùng kích hoạt 4×4 quanh (i, j)</div>
            <div class="mat-4x4" id="q5Pool4x4"></div>
          </div>
          <svg width="42" height="28" viewBox="0 0 42 28" style="margin-top:22px; flex-shrink:0;">
            <line x1="2" y1="14" x2="32" y2="14" stroke="#1f2937" stroke-width="2.2"/>
            <polygon points="32,8 41,14 32,20" fill="#1f2937"/>
          </svg>
          <div class="mat-col">
            <div class="mat-hdr">MaxPool 2×2</div>
            <div class="mat-2x2" id="q5Pool2x2"></div>
          </div>
        </div>
        <div class="box-footer">
          Trong <code>DigitConvolutionalModel</code> (Q5): Ma trận tích chập <b>26×26</b> được duỗi phẳng (<code>flatten</code>) thành vector <b>676</b> chiều đưa vào mạng kết nối đầy đủ.
        </div>
      </div>
    </div>

    <!-- BOTTOM ROW: FULLY CONNECTED + OUTPUT WITH STRICTLY HORIZONTAL DASHED LINES -->
    <div class="cnn-row-bot" id="cnnBotRow">
      <svg class="overlay-svg" id="cnnBotSvg"></svg>

      <!-- BOX 5: FULLY CONNECTED -->
      <div class="box">
        <div class="box-title">Fully connected</div>
        <svg id="q5FcSvg" style="width:100%; flex:1; min-height:285px; display:block;"></svg>
        <div class="box-footer">
          Kiến trúc PyTorch thực tế: <code>Flatten(676) &rarr; Linear(676, 128) &rarr; ReLU &rarr; Linear(128, 10)</code>
        </div>
      </div>

      <!-- BOX 6: OUTPUT -->
      <div class="box">
        <div class="box-title">Output</div>
        <div id="q5OutputBars" class="bars-sync-list"></div>
        <div class="box-footer">
          Xác suất dự đoán <code>softmax(logits)</code> trên 10 lớp chữ số
        </div>
      </div>
    </div>
  </div>

  <!-- ===================================================================== -->
  <!-- VIEW Q1: BINARY PERCEPTRON                                            -->
  <!-- ===================================================================== -->
  <div class="view-section" id="view-q1">
    <h1 class="poster-title">Binary Perceptron</h1>
    <div class="poster-subtitle">CS 188 Project 5 — Question 1: Linear Decision Boundary &amp; Mistake-Driven Weight Update</div>
    <div class="cnn-row-top" style="grid-template-columns: 1.05fr 1.15fr;">
      <div class="box">
        <div class="box-title">Input Space (2D Dataset &amp; Boundary)</div>
        <div style="flex:1; display:flex; align-items:center; justify-content:center;">
          <canvas id="q1Canvas" width="340" height="300" style="border:1.8px solid #1f2937; cursor:pointer;"></canvas>
        </div>
        <div class="box-footer">Nhấp chuột vào vị trí bất kỳ trên mặt phẳng <code>[-3, 3] × [-3, 3]</code> để kiểm tra điểm <code>(x₀, x₁)</code></div>
      </div>
      <div class="box">
        <div class="box-title">Perceptron Computation &amp; Output</div>
        <div id="q1Readout" class="formula-live" style="font-size:0.86rem; margin-bottom:10px;"></div>
        <svg id="q1Svg" viewBox="0 0 460 190" style="width:100%; height:190px; display:block; margin:4px 0;"></svg>
        <div class="formula" style="font-size:1.03rem;">y&#770; = +1 if (w &middot; x &ge; 0) else -1 &nbsp;|&nbsp; Update: w &larr; w + y &middot; x</div>
        <div id="q1Bars" style="margin-top:12px;"></div>
      </div>
    </div>
  </div>

  <!-- ===================================================================== -->
  <!-- VIEW Q2: NON-LINEAR REGRESSION SIN(X)                                 -->
  <!-- ===================================================================== -->
  <div class="view-section" id="view-q2">
    <h1 class="poster-title">Non-Linear Regression</h1>
    <div class="poster-subtitle">CS 188 Project 5 — Question 2: Approximating sin(x) on [-2&pi;, 2&pi;] with Multi-Layer Perceptron</div>
    <div class="toolbar">
      <label style="font-weight:700; font-size:0.86rem;">Chọn giá trị đầu vào x &isin; [-2&pi;, 2&pi;]: <b id="q2XLbl">1.57</b> rad</label>
      <input type="range" id="q2Slider" min="-6.28" max="6.28" step="0.05" value="1.57" style="width:340px;" oninput="updateQ2()">
      <span id="q2Badge" style="font-weight:800; color:var(--blue); font-size:0.86rem;"></span>
    </div>
    <div class="cnn-row-top" style="grid-template-columns: 1.15fr 1fr;">
      <div class="box">
        <div class="box-title">Function Approximation Curve</div>
        <canvas id="q2Canvas" width="500" height="275" style="width:100%; border:1.5px solid #cbd5e1; display:block;"></canvas>
        <div class="formula" style="font-size:1rem;">L<sub>MSE</sub>(y&#770;, y) = (1/N) &sum; (f<sub>&theta;</sub>(x) - sin(x))<sup>2</sup> &le; 0.02</div>
      </div>
      <div class="box">
        <div class="box-title">MLP Network (1 &rarr; 128 &rarr; 128 &rarr; 1)</div>
        <svg id="q2FcSvg" viewBox="0 0 440 245" style="width:100%; height:245px; display:block;"></svg>
        <div id="q2Stats" class="formula-live" style="font-size:0.84rem; margin-top:auto;"></div>
      </div>
    </div>
  </div>

  <!-- ===================================================================== -->
  <!-- VIEW Q3: HANDWRITTEN DIGIT CLASSIFICATION (MLP)                       -->
  <!-- ===================================================================== -->
  <div class="view-section" id="view-q3">
    <h1 class="poster-title">Handwritten Digit Classification (MLP)</h1>
    <div class="poster-subtitle">CS 188 Project 5 — Question 3: Flattened 784-Vector Multi-Layer Perceptron (Test Accuracy &ge; 97%)</div>
    <div class="toolbar">
      <div><span style="font-weight:700; font-size:0.84rem;">Chọn mẫu chữ số MNIST: </span><span id="q3DigitBtns" style="display:inline-flex; gap:4px;"></span></div>
      <div style="font-size:0.82rem; color:var(--muted);">Tầng cuối trả về trực tiếp 10 logits (không đặt ReLU ở đầu ra)</div>
    </div>
    <div id="q3RowWrap" style="position:relative; display:grid; grid-template-columns: 245px 1.38fr 290px; gap:22px; align-items:stretch;">
      <svg class="overlay-svg" id="q3BotSvg"></svg>
      <div class="box">
        <div class="box-title">Input (28×28 &rarr; 784)</div>
        <div style="flex:1; display:flex; flex-direction:column; align-items:center; justify-content:center;">
          <canvas id="q3Canvas" width="204" height="204" style="border:1.8px solid #1f2937; display:block;"></canvas>
          <div style="margin-top:12px; font-size:0.75rem; font-weight:700; color:var(--muted);">Vector phẳng 1D (1 × 784):</div>
          <canvas id="q3Barcode" width="204" height="22" style="border:1.4px solid #1f2937; display:block; margin-top:4px;"></canvas>
        </div>
        <div class="box-footer">Ảnh 2 chiều bị duỗi phẳng thành 784 đặc trưng độc lập</div>
      </div>
      <div class="box">
        <div class="box-title">Fully Connected (784 &rarr; 256 &rarr; 128 &rarr; 10)</div>
        <svg id="q3FcSvg" style="width:100%; flex:1; min-height:285px; display:block;"></svg>
        <div class="box-footer">Hai tầng ẩn kích hoạt <code>ReLU</code> + một tầng tuyến tính xuất 10 logits</div>
      </div>
      <div class="box">
        <div class="box-title">Output (0–9)</div>
        <div id="q3OutputBars" class="bars-sync-list"></div>
        <div class="box-footer">Phân phối <code>Cross-Entropy / Softmax</code></div>
      </div>
    </div>
  </div>

  <!-- ===================================================================== -->
  <!-- VIEW Q4: LANGUAGE IDENTIFICATION (RECURRENT NEURAL NETWORK)           -->
  <!-- ===================================================================== -->
  <div class="view-section" id="view-q4">
    <h1 class="poster-title">Language Identification (RNN)</h1>
    <div class="poster-subtitle">CS 188 Project 5 — Question 4: Recurrent Neural Network over Variable-Length Character Sequences</div>
    <div class="toolbar">
      <div style="display:flex; gap:6px; align-items:center;">
        <input type="text" id="q4WordInput" value="eternidad" style="width:170px; font-weight:700;">
        <button class="btn" onclick="runQ4(true)">▶ Chạy từng ký tự</button>
      </div>
      <div style="display:flex; gap:5px; flex-wrap:wrap;">
        <button class="btn light" onclick="setQ4Word('discussed')">discussed (EN)</button>
        <button class="btn light" onclick="setQ4Word('eternidad')">eternidad (ES)</button>
        <button class="btn light" onclick="setQ4Word('itseänne')">itseänne (FI)</button>
        <button class="btn light" onclick="setQ4Word('paleis')">paleis (NL)</button>
        <button class="btn light" onclick="setQ4Word('mieszkać')">mieszkać (PL)</button>
      </div>
    </div>
    <div style="display:grid; grid-template-columns: 1.58fr 1fr; gap:18px;">
      <div class="box">
        <div class="box-title">Unrolled Recurrent Neural Network (Shared Weights W<sub>x</sub>, W<sub>h</sub>)</div>
        <svg id="q4RnnSvg" viewBox="0 0 620 225" style="width:100%; height:225px; display:block;"></svg>
        <div class="formula" style="font-size:1rem;">h<sub>1</sub> = ReLU(x<sub>0</sub>W<sub>x</sub> + b<sub>x</sub>), &nbsp;&nbsp; h<sub>t+1</sub> = ReLU(x<sub>t</sub>W<sub>x</sub> + h<sub>t</sub>W<sub>h</sub> + b)</div>
        <div id="q4StepInfo" class="formula-live"></div>
      </div>
      <div class="box">
        <div class="box-title">Output (5 Languages)</div>
        <div id="q4Bars" style="flex:1; display:flex; flex-direction:column; justify-content:space-around; padding:12px 4px;"></div>
        <div class="box-footer">Trạng thái ẩn cuối <code>h<sub>L</sub></code> tổng hợp toàn bộ chuỗi ký tự</div>
      </div>
    </div>
  </div>

  <!-- ===================================================================== -->
  <!-- VIEW Q6 & Q7: CAUSAL SELF-ATTENTION & CHARACTER-GPT                   -->
  <!-- ===================================================================== -->
  <div class="view-section" id="view-q67">
    <h1 class="poster-title">Scaled Dot-Product Attention &amp; Character-GPT</h1>
    <div class="poster-subtitle">CS 188 Project 5 — Question 6 (Causal Masking) &amp; Question 7 (Shakespeare Generative Transformer)</div>
    <div class="toolbar">
      <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
        <label style="font-size:0.84rem; font-weight:700;">Prompt:</label>
        <input type="text" id="q67Prompt" value="ROMEO: " style="width:150px; font-weight:700;">
        <label style="font-size:0.84rem; font-weight:700;">Temp: <b id="q67TempVal">0.75</b></label>
        <input type="range" id="q67Temp" min="0.3" max="1.2" step="0.05" value="0.75" oninput="document.getElementById('q67TempVal').innerText=this.value">
        <button class="btn" onclick="runQ67()">▶ Tính Attention &amp; Sinh Kịch</button>
      </div>
    </div>
    <div style="display:grid; grid-template-columns: 1.18fr 0.82fr; gap:18px; margin-bottom:16px;">
      <div class="box">
        <div class="box-title">Causal Self-Attention Matrix (Q6)</div>
        <div id="q6HeatmapWrap" style="overflow-x:auto; flex:1; display:flex; align-items:center;"></div>
        <div class="formula" style="font-size:1rem;">Attention(Q, K, V) = softmax( Mask( QK<sup>T</sup> / &radic;d<sub>k</sub> ) ) V</div>
      </div>
      <div class="box">
        <div class="box-title">Transformer Block &amp; Next-Char Output</div>
        <div style="font-size:0.77rem; background:#f8fafc; border:1.2px solid #cbd5e1; padding:7px; text-align:center; margin-bottom:10px; font-weight:700; line-height:1.4;">
          Embed &rarr; [ Attention &rarr; Add &amp; Norm &rarr; Linear+ReLU &rarr; Add &amp; Norm ] &times; L &rarr; Norm &rarr; Linear
        </div>
        <div id="q7NextBars" style="flex:1; display:flex; flex-direction:column; justify-content:space-around;"></div>
      </div>
    </div>
    <div class="box">
      <div class="box-title">Generated Shakespeare Dialogue (Q7 Character-GPT)</div>
      <pre id="q7GenText" style="background:#f8fafc; border:1.5px solid #1f2937; padding:12px; margin:0; white-space:pre-wrap; font-family:Consolas,monospace; font-size:0.88rem; line-height:1.45;"></pre>
    </div>
  </div>
</div>

<script>
const INIT = __INIT_JSON__;
let lastQ3Data = null;
let currentQ3Digit = '3';

function selectQuestion(q) {
  const order = ['q1', 'q2', 'q3', 'q4', 'q5', 'q67'];
  document.querySelectorAll('.q-tab').forEach((b, i) => b.classList.toggle('active', order[i] === q));
  document.querySelectorAll('.view-section').forEach(s => s.classList.remove('active'));
  document.getElementById('view-' + q).classList.add('active');
  if (q !== 'q5') stopQ5Timer();
  if (q === 'q1') drawQ1(0.6, 0.8);
  if (q === 'q2') updateQ2();
  if (q === 'q3') loadQ3Sample(currentQ3Digit);
  if (q === 'q4') runQ4(true);
  if (q === 'q5') requestAnimationFrame(drawQ5All);
  if (q === 'q67' && !document.getElementById('q7GenText').innerText) runQ67();
}

function jetColor(t) {
  t = Math.max(0, Math.min(1, t));
  const r = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 3))));
  const g = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 2))));
  const b = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 1))));
  return `rgb(${r},${g},${b})`;
}

// ============================================================================
// SHARED PIXEL-EXACT FC NETWORK + STRICTLY HORIZONTAL CONNECTOR RENDERER
// Guarantees y_neuron[i] === y_bar[i] (0.00px slant!) across Q5 and Q3!
// ============================================================================
function renderSyncedFcAndBars(rowId, overlaySvgId, fcSvgId, barsId, layersAct, layerHeaders, labels, probs, activeScale, barScale) {
  // 1) Render Output Bars first so DOM establishes exact row heights
  const topIdx = probs.indexOf(Math.max(...probs));
  const barsEl = document.getElementById(barsId);
  barsEl.innerHTML = labels.map((lbl, i) => {
    const pct = Math.round(probs[i] * 100 * barScale);
    return `<div class="out-row">
      <span class="out-lbl">${lbl}</span>
      <div class="out-track"><div class="out-fill ${i === topIdx && barScale > 0.8 ? 'top' : ''}" style="width:${pct}%"></div></div>
      <span class="out-pct">${pct}%</span>
    </div>`;
  }).join('');

  // 2) Measure exact pixel coordinates of fcSvg, overlaySvg, and every .out-row
  const fcSvg = document.getElementById(fcSvgId);
  const ovSvg = document.getElementById(overlaySvgId);
  fcSvg.style.overflow = 'visible';
  const rOv = ovSvg.getBoundingClientRect();
  const rFc = fcSvg.getBoundingClientRect();
  if (rFc.width < 20 || rFc.height < 20) return;

  const W = rFc.width;
  const H = rFc.height;
  fcSvg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  const barRows = barsEl.querySelectorAll('.out-row');
  const outYs = Array.from(barRows).map(el => {
    const rb = el.getBoundingClientRect();
    return (rb.top + rb.height / 2) - rFc.top;
  });

  const yMin = outYs[0];
  const yMax = outYs[outYs.length - 1];
  const yMid = (yMin + yMax) / 2;
  const maxSpan = yMax - yMin;

  const padLeft = 42;
  const padRight = 26;
  const xs = layersAct.map((_, idx) => padLeft + idx * ((W - padLeft - padRight) / (layersAct.length - 1)));

  const coords = layersAct.map((arr, lIdx) => {
    if (lIdx === layersAct.length - 1 && arr.length === outYs.length) {
      return arr.map((val, i) => ({ x: xs[lIdx], y: outYs[i], v: val * activeScale }));
    }
    const n = arr.length;
    const span = maxSpan * Math.min(0.96, (n - 1) / 8.5);
    const y0 = yMid - span / 2;
    return arr.map((val, i) => ({
      x: xs[lIdx],
      y: n === 1 ? yMid : y0 + i * (span / (n - 1)),
      v: val * activeScale
    }));
  });

  // Layer column headers cleanly at y = 14 (well above yMin >= 36)
  let headersSvg = '';
  if (layerHeaders && layerHeaders.length === xs.length) {
    layerHeaders.forEach((hTxt, idx) => {
      const anchor = idx === 0 ? 'start' : (idx === xs.length - 1 ? 'end' : 'middle');
      const hx = idx === 0 ? Math.max(6, xs[idx] - 18) : (idx === xs.length - 1 ? Math.min(W - 4, xs[idx] + 10) : xs[idx]);
      headersSvg += `<text x="${hx}" y="14" text-anchor="${anchor}" font-size="10.5" font-weight="700" fill="#475569">${hTxt}</text>`;
    });
  }

  let edgesSvg = '';
  for (let l = 0; l < coords.length - 1; l++) {
    for (const a of coords[l]) {
      for (const b of coords[l + 1]) {
        const strength = Math.min(1, (a.v + b.v) * 0.5);
        const op = (0.11 + 0.55 * strength).toFixed(2);
        const col = strength > 0.42 ? '#2563eb' : '#94a3b8';
        edgesSvg += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="${col}" stroke-width="${strength > 0.48 ? 1.25 : 0.75}" stroke-opacity="${op}"/>`;
      }
    }
  }

  const nodeR = 8.2;
  let nodesSvg = '';
  coords.forEach(layer => {
    layer.forEach(nd => {
      const fill = nd.v > 0.08
        ? `rgba(37, 99, 235, ${(0.22 + 0.78 * Math.min(1, nd.v)).toFixed(2)})`
        : '#9ca3af';
      nodesSvg += `<circle cx="${nd.x}" cy="${nd.y}" r="${nodeR}" fill="${fill}" stroke="#1f2937" stroke-width="1.6"/>`;
    });
  });
  fcSvg.innerHTML = headersSvg + edgesSvg + nodesSvg;

  // 3) Draw STRICTLY HORIZONTAL (y1 === y2!) dashed lines from Output Neuron i -> Label i
  const xNeuronRight = (rFc.left - rOv.left) + xs[xs.length - 1] + nodeR + 3;
  let horizLines = '';
  barRows.forEach((barEl, i) => {
    const rb = barEl.getBoundingClientRect();
    const yExact = (rb.top + rb.height / 2) - rOv.top;
    const xBarLeft = (rb.left - rOv.left) - 7;
    const isTop = i === topIdx && barScale > 0.8;
    horizLines += `<line x1="${xNeuronRight}" y1="${yExact}" x2="${xBarLeft}" y2="${yExact}" stroke="${isTop ? '#16a34a' : '#64748b'}" stroke-width="${isTop ? 1.8 : 1.25}" stroke-dasharray="4,4"/>`;
    horizLines += `<circle cx="${xBarLeft}" cy="${yExact}" r="2.2" fill="${isTop ? '#16a34a' : '#64748b'}"/>`;
  });
  ovSvg.innerHTML = horizLines;
}

// ============================================================================
// QUESTION 5: CONVOLUTIONAL NEURAL NETWORKS
// ============================================================================
let q5Pixels = INIT.samples['8'].slice();
let q5Data = null;
let scanR = 0, scanC = 0;
let scanDoneCount = 0;
let q5Timer = null;
let q5Playing = true;
let focusedFmapIdx = 3;

const inCanvas = document.getElementById('q5InputCanvas');
const inCtx = inCanvas.getContext('2d');
const convCanvas = document.getElementById('q5ConvCanvas');
const convCtx = convCanvas.getContext('2d');

['q5DigitBtns', 'q3DigitBtns'].forEach(holderId => {
  const wrap = document.getElementById(holderId);
  for (let d = 0; d < 10; d++) {
    const b = document.createElement('button');
    b.className = 'btn light';
    b.innerText = d;
    b.onclick = () => holderId === 'q5DigitBtns' ? loadQ5Sample(String(d)) : loadQ3Sample(String(d));
    wrap.appendChild(b);
  }
});

function focusFmap(idx) {
  focusedFmapIdx = idx;
  const baseZ = [11, 12, 13, 14];
  for (let i = 0; i < 4; i++) {
    const card = document.getElementById('fcard' + i);
    card.classList.toggle('focused', i === idx);
    card.style.zIndex = i === idx ? 26 : baseZ[i];
  }
  document.querySelectorAll('#fmapLegend .fmap-pill').forEach((p, i) => p.classList.toggle('active', i === idx));
}

let isPointerDownQ5 = false;
let prevDrawR = null, prevDrawC = null;
let q5InputMode = 'roi'; // 'draw' = paint strokes with ROI frozen | 'roi' = move 3x3 ROI without painting

function setQ5InputMode(mode) {
  q5InputMode = mode;
  const drawBtn = document.getElementById('modeDrawBtn');
  const roiBtn = document.getElementById('modeRoiBtn');
  const activeCss = 'background:#dbeafe; border-color:#2563eb; color:#1d4ed8;';
  drawBtn.setAttribute('style', mode === 'draw' ? activeCss : '');
  roiBtn.setAttribute('style', mode === 'roi' ? activeCss : '');
  document.getElementById('q5InputHint').innerHTML = mode === 'draw'
    ? 'Đang ở chế độ <b>Vẽ tay</b>: Kéo chuột để vẽ chữ số (vùng <b>ROI đỏ đứng yên</b>; vẽ xong bấm <b>▶ Quét tiếp</b> hoặc <b>⚡ Quét xong ngay</b>)'
    : 'Đang ở chế độ <b>Đặt ROI 3×3</b>: Nhấp/kéo trên ảnh để di chuyển cửa sổ <code>(i, j)</code> mà không làm lem nét vẽ';
}

function paintBrushAt(r, c) {
  for (let dr = -1; dr <= 1; dr++) {
    for (let dc = -1; dc <= 1; dc++) {
      const nr = r + dr, nc = c + dc;
      if (nr >= 0 && nr < 28 && nc >= 0 && nc < 28) {
        const val = (dr === 0 && dc === 0) ? 0.98 : ((dr === 0 || dc === 0) ? 0.62 : 0.28);
        q5Pixels[nr * 28 + nc] = Math.max(q5Pixels[nr * 28 + nc], val);
      }
    }
  }
}

function paintStrokeSegment(r0, c0, r1, c1) {
  const steps = Math.max(1, Math.abs(r1 - r0), Math.abs(c1 - c0));
  for (let s = 0; s <= steps; s++) {
    const rr = Math.round(r0 + (r1 - r0) * (s / steps));
    const cc = Math.round(c0 + (c1 - c0) * (s / steps));
    paintBrushAt(rr, cc);
  }
}

inCanvas.addEventListener('mousedown', e => {
  const rect = inCanvas.getBoundingClientRect();
  const c = Math.floor((e.clientX - rect.left) / (rect.width / 28));
  const r = Math.floor((e.clientY - rect.top) / (rect.height / 28));
  isPointerDownQ5 = true;

  if (q5InputMode === 'draw') {
    // Freeze ROI completely — ONLY draw pixels!
    prevDrawR = r; prevDrawC = c;
    paintBrushAt(r, c);
    drawQ5InputGrid();
  } else {
    // Move 3x3 ROI ONLY — do NOT paint pixels onto image!
    stopQ5Timer();
    scanR = Math.max(0, Math.min(25, r));
    scanC = Math.max(0, Math.min(25, c));
    scanDoneCount = Math.max(scanDoneCount, scanR * 26 + scanC + 1);
    drawQ5All();
  }
});

inCanvas.addEventListener('mousemove', e => {
  if (!isPointerDownQ5) return;
  const rect = inCanvas.getBoundingClientRect();
  const c = Math.floor((e.clientX - rect.left) / (rect.width / 28));
  const r = Math.floor((e.clientY - rect.top) / (rect.height / 28));

  if (q5InputMode === 'draw') {
    paintStrokeSegment(prevDrawR ?? r, prevDrawC ?? c, r, c);
    prevDrawR = r; prevDrawC = c;
    drawQ5InputGrid();
  } else {
    scanR = Math.max(0, Math.min(25, r));
    scanC = Math.max(0, Math.min(25, c));
    scanDoneCount = Math.max(scanDoneCount, scanR * 26 + scanC + 1);
    drawQ5All();
  }
});

window.addEventListener('mouseup', () => {
  if (!isPointerDownQ5) return;
  isPointerDownQ5 = false;
  prevDrawR = null; prevDrawC = null;
  if (q5InputMode === 'draw') {
    refreshQ5Backend(true);
  }
});

convCanvas.addEventListener('click', e => {
  const rect = convCanvas.getBoundingClientRect();
  scanC = Math.max(0, Math.min(25, Math.floor((e.clientX - rect.left) / (rect.width / 26))));
  scanR = Math.max(0, Math.min(25, Math.floor((e.clientY - rect.top) / (rect.height / 26))));
  stopQ5Timer();
  scanDoneCount = 676;
  drawQ5All();
});

function clearInputGrid() {
  stopQ5Timer();
  setQ5InputMode('draw');
  q5Pixels = new Array(784).fill(0);
  scanR = 0; scanC = 0; scanDoneCount = 0;
  refreshQ5Backend(true);
}

function loadQ5Sample(d) {
  setQ5InputMode('roi');
  q5Pixels = INIT.samples[d].slice();
  scanR = 0; scanC = 0; scanDoneCount = 0;
  refreshQ5Backend(false);
}

async function refreshQ5Backend(keepPaused) {
  const kernel_mode = document.getElementById('q5KernelSelect').value;
  q5Data = await fetch('/api/q5_cnn', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({pixels: q5Pixels, kernel_mode})
  }).then(r => r.json());
  renderKernelBox(q5Data.kernel);
  if (!keepPaused) {
    scanR = 0; scanC = 0; scanDoneCount = 1;
    startQ5Timer();
  } else {
    drawQ5All();
  }
}

function renderKernelBox(K) {
  const grid = document.getElementById('q5KernelGrid');
  let html = '';
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const v = K[r][c];
      let bg = '#4b5563';
      if (v > 0.05) bg = '#dc2626';
      else if (v < -0.05) bg = '#2563eb';
      const txt = Number.isInteger(v) ? String(v) : v.toFixed(2);
      html += `<div class="k-cell" style="background:${bg};">${txt}</div>`;
    }
  }
  grid.innerHTML = html;
}

function startQ5Timer() {
  stopQ5Timer();
  q5Playing = true;
  document.getElementById('q5PlayBtn').innerText = '⏸ Tạm dừng';
  q5Timer = setInterval(() => {
    for (let step = 0; step < 6; step++) {
      if (scanDoneCount < 676) {
        scanR = Math.floor(scanDoneCount / 26);
        scanC = scanDoneCount % 26;
        scanDoneCount++;
      } else {
        stopQ5Timer();
        break;
      }
    }
    drawQ5All();
  }, 40);
}

function stopQ5Timer() {
  if (q5Timer) clearInterval(q5Timer);
  q5Timer = null;
  q5Playing = false;
  document.getElementById('q5PlayBtn').innerText = '▶ Quét tiếp';
}

function toggleQ5Scan() {
  if (q5Playing) stopQ5Timer();
  else {
    if (scanDoneCount >= 676) { scanDoneCount = 0; scanR = 0; scanC = 0; }
    startQ5Timer();
  }
}

function stepQ5Scan() {
  stopQ5Timer();
  if (scanDoneCount >= 676) scanDoneCount = 0;
  scanR = Math.floor(scanDoneCount / 26);
  scanC = scanDoneCount % 26;
  scanDoneCount++;
  drawQ5All();
}

function finishQ5Scan() {
  stopQ5Timer();
  scanDoneCount = 676;
  scanR = 10; scanC = 11;
  drawQ5All();
}

function drawQ5InputGrid() {
  const cell = 9;
  inCtx.clearRect(0, 0, 252, 252);
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < 28; c++) {
      const v = q5Pixels[r * 28 + c];
      if (v <= 0.02) {
        inCtx.fillStyle = '#dbe4f3';
      } else {
        const shade = Math.round(235 * (1 - v));
        inCtx.fillStyle = `rgb(${shade},${shade},${Math.min(255, shade + 18)})`;
      }
      inCtx.fillRect(c * cell, r * cell, cell, cell);
      inCtx.strokeStyle = '#94a3b8';
      inCtx.lineWidth = 0.5;
      inCtx.strokeRect(c * cell, r * cell, cell, cell);
    }
  }
  inCtx.fillStyle = 'rgba(220, 38, 38, 0.28)';
  inCtx.fillRect(scanC * cell, scanR * cell, cell * 3, cell * 3);
  inCtx.strokeStyle = '#dc2626';
  inCtx.lineWidth = 2.4;
  inCtx.strokeRect(scanC * cell + 1, scanR * cell + 1, cell * 3 - 2, cell * 3 - 2);
}

function drawQ5ConvGrid() {
  if (!q5Data) return;
  const cell = 9;
  const conv = q5Data.conv_26;
  const maxAbs = Math.max(1e-5, q5Data.conv_max_abs);
  convCtx.clearRect(0, 0, 234, 234);

  for (let r = 0; r < 26; r++) {
    for (let c = 0; c < 26; c++) {
      const idx = r * 26 + c;
      if (idx < scanDoneCount) {
        const val = conv[idx];
        const norm = Math.min(1, Math.max(0, (val + maxAbs * 0.25) / (maxAbs * 1.25)));
        convCtx.fillStyle = jetColor(norm);
      } else {
        convCtx.fillStyle = '#dbe4f3';
      }
      convCtx.fillRect(c * cell, r * cell, cell, cell);
      convCtx.strokeStyle = idx < scanDoneCount ? 'rgba(15,23,42,0.22)' : '#94a3b8';
      convCtx.lineWidth = 0.5;
      convCtx.strokeRect(c * cell, r * cell, cell, cell);
    }
  }
  convCtx.fillStyle = '#ffffff';
  convCtx.fillRect(scanC * cell + 2, scanR * cell + 2, cell - 4, cell - 4);
  convCtx.strokeStyle = '#dc2626';
  convCtx.lineWidth = 2.2;
  convCtx.strokeRect(scanC * cell + 0.5, scanR * cell + 0.5, cell - 1, cell - 1);

  const K = q5Data.kernel;
  let terms = [];
  let sum = 0;
  for (let m = 0; m < 3; m++) {
    for (let n = 0; n < 3; n++) {
      const iv = q5Pixels[(scanR + m) * 28 + (scanC + n)];
      const kv = K[m][n];
      sum += iv * kv;
      if (Math.abs(iv * kv) > 0.05 && terms.length < 4) {
        terms.push(`(${iv.toFixed(1)}×${Number.isInteger(kv) ? kv : kv.toFixed(1)})`);
      }
    }
  }
  const termsStr = terms.length ? terms.join(' + ') + (terms.length >= 4 ? ' + …' : '') : '0';
  document.getElementById('q5LiveCalc').innerText =
    `Tại (i=${scanR}, j=${scanC}):  S(${scanR}, ${scanC}) = ${termsStr} = ${sum.toFixed(2)}`;
}

function drawQ5FeatureMapsAndPooling() {
  if (!q5Data) return;
  const ratio = scanDoneCount / 676.0;
  q5Data.feature_maps.forEach((fmap, idx) => {
    const cv = document.getElementById('fmap' + idx);
    const cx = cv.getContext('2d');
    const tmp = document.createElement('canvas'); tmp.width = 26; tmp.height = 26;
    const tcx = tmp.getContext('2d');
    const img = tcx.createImageData(26, 26);
    let mx = 1e-5;
    for (let v of fmap) if (Math.abs(v) > mx) mx = Math.abs(v);
    for (let i = 0; i < 676; i++) {
      if (i < scanDoneCount) {
        const rgb = jetColor(Math.max(0, fmap[i]) / mx).match(/\d+/g).map(Number);
        img.data[i*4] = rgb[0]; img.data[i*4+1] = rgb[1]; img.data[i*4+2] = rgb[2]; img.data[i*4+3] = 255;
      } else {
        img.data[i*4] = 203; img.data[i*4+1] = 213; img.data[i*4+2] = 225; img.data[i*4+3] = 255;
      }
    }
    tcx.putImageData(img, 0, 0);
    cx.imageSmoothingEnabled = false;
    cx.drawImage(tmp, 0, 0, cv.width, cv.height);
  });

  const r0 = Math.min(22, Math.max(0, scanR - 1));
  const c0 = Math.min(22, Math.max(0, scanC - 1));
  const conv = q5Data.conv_26;
  let mx = Math.max(1e-5, q5Data.conv_max_abs);
  let patch4 = [];
  for (let dr = 0; dr < 4; dr++) {
    let row = [];
    for (let dc = 0; dc < 4; dc++) {
      const raw = Math.max(0, conv[(r0 + dr) * 26 + (c0 + dc)]);
      row.push(Math.round((raw / mx) * 9));
    }
    patch4.push(row);
  }
  let pool2 = [
    [Math.max(patch4[0][0], patch4[0][1], patch4[1][0], patch4[1][1]), Math.max(patch4[0][2], patch4[0][3], patch4[1][2], patch4[1][3])],
    [Math.max(patch4[2][0], patch4[2][1], patch4[3][0], patch4[3][1]), Math.max(patch4[2][2], patch4[2][3], patch4[3][2], patch4[3][3])]
  ];
  let html4 = '';
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const br = Math.floor(r / 2), bc = Math.floor(c / 2);
      const isMax = patch4[r][c] === pool2[br][bc] && patch4[r][c] > 0;
      html4 += `<div class="m-cell ${isMax ? 'win' : ''}">${patch4[r][c]}</div>`;
    }
  }
  document.getElementById('q5Pool4x4').innerHTML = html4;
  document.getElementById('q5Pool2x2').innerHTML =
    pool2.flat().map(v => `<div class="m-cell ${v > 0 ? 'win' : ''}">${ratio > 0.08 ? v : ''}</div>`).join('');
}

function drawQ5TopConnectors() {
  const topSvg = document.getElementById('cnnTopSvg');
  const rTop = topSvg.getBoundingClientRect();
  const rIn = inCanvas.getBoundingClientRect();
  const rK = document.getElementById('q5KernelGrid').getBoundingClientRect();
  const rConv = convCanvas.getBoundingClientRect();
  if (rTop.width < 20) return;

  const cell = rIn.width / 28;
  const wxRight = (rIn.left - rTop.left) + (scanC + 3) * cell;
  const wyTop = (rIn.top - rTop.top) + scanR * cell;
  const wyBot = wyTop + 3 * cell;

  const kxLeft = rK.left - rTop.left;
  const kyTop = rK.top - rTop.top;
  const kyBot = rK.bottom - rTop.top;
  const kxRight = rK.right - rTop.left;

  const cCell = rConv.width / 26;
  const cxTarget = (rConv.left - rTop.left) + scanC * cCell;
  const cyTop = (rConv.top - rTop.top) + scanR * cCell;
  const cyBot = cyTop + cCell;

  topSvg.innerHTML = `
    <line x1="${wxRight}" y1="${wyTop}" x2="${kxLeft}" y2="${kyTop}" stroke="#475569" stroke-width="1.35" stroke-dasharray="5,4"/>
    <line x1="${wxRight}" y1="${wyBot}" x2="${kxLeft}" y2="${kyBot}" stroke="#475569" stroke-width="1.35" stroke-dasharray="5,4"/>
    <line x1="${kxRight}" y1="${kyTop}" x2="${cxTarget}" y2="${cyTop}" stroke="#475569" stroke-width="1.35" stroke-dasharray="5,4"/>
    <line x1="${kxRight}" y1="${kyBot}" x2="${cxTarget}" y2="${cyBot}" stroke="#475569" stroke-width="1.35" stroke-dasharray="5,4"/>
  `;
}

function drawQ5All() {
  if (!q5Data) return;
  drawQ5InputGrid();
  drawQ5ConvGrid();
  drawQ5FeatureMapsAndPooling();
  const activeScale = scanDoneCount >= 660 ? 1.0 : Math.min(0.35, scanDoneCount / 676);
  const barScale = scanDoneCount >= 660 ? 1.0 : 0.0;
  const digitsLbl = ['Số 0','Số 1','Số 2','Số 3','Số 4','Số 5','Số 6','Số 7','Số 8','Số 9'];
  renderSyncedFcAndBars(
    'cnnBotRow', 'cnnBotSvg', 'q5FcSvg', 'q5OutputBars',
    q5Data.fc_layers, ['Flatten (676)', 'Hidden 1 (ReLU)', 'Hidden 2', 'Logits (10)'],
    digitsLbl, q5Data.probs, activeScale, barScale
  );
  drawQ5TopConnectors();
}

window.addEventListener('resize', () => {
  if (document.getElementById('view-q5').classList.contains('active')) drawQ5All();
  if (document.getElementById('view-q3').classList.contains('active') && lastQ3Data) renderQ3Synced();
});

// ============================================================================
// QUESTION 1: PERCEPTRON (PILL-BADGED WEIGHTS — ZERO TEXT/LINE OVERLAP!)
// ============================================================================
const q1Cv = document.getElementById('q1Canvas');
q1Cv.addEventListener('click', e => {
  const rect = q1Cv.getBoundingClientRect();
  const x0 = ((e.clientX - rect.left) / rect.width) * 6 - 3;
  const x1 = 3 - ((e.clientY - rect.top) / rect.height) * 6;
  drawQ1(x0, x1);
});

function renderSimpleBars(containerId, labels, probs) {
  const topIdx = probs.indexOf(Math.max(...probs));
  document.getElementById(containerId).innerHTML = labels.map((lbl, i) => {
    const pct = Math.round(probs[i] * 100);
    return `<div class="out-row" style="grid-template-columns: 78px 1fr 46px; margin: 5px 0;">
      <span class="out-lbl">${lbl}</span>
      <div class="out-track"><div class="out-fill ${i === topIdx ? 'top' : ''}" style="width:${pct}%"></div></div>
      <span class="out-pct">${pct}%</span>
    </div>`;
  }).join('');
}

async function drawQ1(x0, x1) {
  const res = await fetch('/api/q1', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({x0, x1})
  }).then(r => r.json());
  const ctx = q1Cv.getContext('2d');
  const W = q1Cv.width, H = q1Cv.height;
  ctx.fillStyle = '#f8fafc'; ctx.fillRect(0, 0, W, H);
  const toX = v => ((v + 3) / 6) * W;
  const toY = v => ((3 - v) / 6) * H;

  ctx.strokeStyle = '#cbd5e1'; ctx.lineWidth = 1;
  for (let g = -2; g <= 2; g++) {
    ctx.beginPath(); ctx.moveTo(toX(g), 0); ctx.lineTo(toX(g), H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, toY(g)); ctx.lineTo(W, toY(g)); ctx.stroke();
  }
  INIT.q1_points.x0.forEach((px, i) => {
    const py = INIT.q1_points.x1[i];
    const lbl = INIT.q1_points.y[i];
    ctx.fillStyle = lbl === 1 ? '#dc2626' : '#2563eb';
    ctx.font = 'bold 13px Consolas';
    ctx.fillText(lbl === 1 ? '+' : '−', toX(px) - 4, toY(py) + 4);
  });

  const [w0, w1, w2] = res.weights;
  ctx.strokeStyle = '#111827'; ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(toX(-3), toY((-w0 * -3 - w2) / w1));
  ctx.lineTo(toX(3), toY((-w0 * 3 - w2) / w1));
  ctx.stroke();

  ctx.beginPath(); ctx.arc(toX(x0), toY(x1), 7, 0, Math.PI * 2);
  ctx.fillStyle = res.pred === 1 ? '#16a34a' : '#dc2626'; ctx.fill();
  ctx.strokeStyle = '#111827'; ctx.lineWidth = 2; ctx.stroke();

  document.getElementById('q1Readout').innerText =
    `x = [${x0.toFixed(2)}, ${x1.toFixed(2)}, 1]  |  w = [${w0.toFixed(2)}, ${w1.toFixed(2)}, ${w2.toFixed(2)}]  =>  w·x = ${res.score.toFixed(2)}  =>  Dự đoán: ${res.pred > 0 ? '+1' : '-1'}`;

  // Clean well-spaced SVG with white pill badges on top of edges so NO line ever touches text!
  document.getElementById('q1Svg').innerHTML = `
    <defs>
      <marker id="arrQ1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
        <polygon points="0,1 8,4 0,7" fill="#1f2937"/>
      </marker>
    </defs>
    <!-- Edges drawn first (underneath pill badges) -->
    <line x1="72" y1="38" x2="238" y2="83" stroke="#1f2937" stroke-width="1.9" marker-end="url(#arrQ1)"/>
    <line x1="72" y1="95" x2="236" y2="95" stroke="#1f2937" stroke-width="1.9" marker-end="url(#arrQ1)"/>
    <line x1="72" y1="152" x2="238" y2="107" stroke="#1f2937" stroke-width="1.9" marker-end="url(#arrQ1)"/>

    <!-- Perfectly horizontal output connector -->
    <line x1="291" y1="95" x2="352" y2="95" stroke="#1f2937" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#arrQ1)"/>

    <!-- Crisp white pill badges for weights (35px vertical separation!) -->
    <rect x="105" y="48" width="92" height="22" rx="5" fill="#ffffff" stroke="#64748b" stroke-width="1.3"/>
    <text x="151" y="63" text-anchor="middle" font-size="11.5" font-weight="800" fill="#111827">w₀ = ${w0.toFixed(1)}</text>

    <rect x="105" y="84" width="92" height="22" rx="5" fill="#ffffff" stroke="#64748b" stroke-width="1.3"/>
    <text x="151" y="99" text-anchor="middle" font-size="11.5" font-weight="800" fill="#111827">w₁ = ${w1.toFixed(1)}</text>

    <rect x="105" y="120" width="92" height="22" rx="5" fill="#ffffff" stroke="#64748b" stroke-width="1.3"/>
    <text x="151" y="135" text-anchor="middle" font-size="11.5" font-weight="800" fill="#111827">w₂ = ${w2.toFixed(1)}</text>

    <!-- Input Nodes -->
    <circle cx="52" cy="36" r="19" fill="#dbeafe" stroke="#1f2937" stroke-width="2"/>
    <text x="52" y="41" text-anchor="middle" font-size="13" font-weight="800">x₀</text>
    <circle cx="52" cy="95" r="19" fill="#dbeafe" stroke="#1f2937" stroke-width="2"/>
    <text x="52" y="100" text-anchor="middle" font-size="13" font-weight="800">x₁</text>
    <circle cx="52" cy="154" r="19" fill="#dbeafe" stroke="#1f2937" stroke-width="2"/>
    <text x="52" y="159" text-anchor="middle" font-size="13" font-weight="800">1</text>

    <!-- Summation Node -->
    <circle cx="265" cy="95" r="26" fill="#fef08a" stroke="#1f2937" stroke-width="2.2"/>
    <text x="265" y="101" text-anchor="middle" font-size="17" font-weight="900">&Sigma;</text>

    <!-- Output Class Box -->
    <rect x="356" y="69" width="84" height="52" rx="5" fill="${res.pred === 1 ? '#dcfce7' : '#fee2e2'}" stroke="#1f2937" stroke-width="2.2"/>
    <text x="398" y="101" text-anchor="middle" font-size="18" font-weight="900" fill="${res.pred === 1 ? '#166534' : '#991b1b'}">${res.pred === 1 ? '+1' : '-1'}</text>
  `;
  renderSimpleBars('q1Bars', ['Class +1', 'Class -1'], res.pred === 1 ? [1, 0] : [0, 1]);
}

// ============================================================================
// QUESTION 2: NON-LINEAR REGRESSION SIN(X)
// ============================================================================
function drawStandaloneFcSvg(svgId, layersAct, headers) {
  const svg = document.getElementById(svgId);
  const W = svg.viewBox.baseVal.width;
  const H = svg.viewBox.baseVal.height;
  const topPad = 34, botPad = 18;
  const usableH = H - topPad - botPad;
  const xs = layersAct.map((_, i) => 52 + i * ((W - 104) / (layersAct.length - 1)));

  const coords = layersAct.map((arr, lIdx) => {
    const n = arr.length;
    const span = Math.min(usableH, (n - 1) * 26);
    const y0 = topPad + (usableH - span) / 2;
    return arr.map((v, i) => ({ x: xs[lIdx], y: n === 1 ? topPad + usableH / 2 : y0 + i * (span / (n - 1)), v }));
  });

  let hdr = headers.map((t, i) => `<text x="${xs[i]}" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#475569">${t}</text>`).join('');
  let edges = '';
  for (let l = 0; l < coords.length - 1; l++) {
    for (const a of coords[l]) {
      for (const b of coords[l + 1]) {
        const s = Math.min(1, (a.v + b.v) * 0.5);
        edges += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="${s > 0.4 ? '#2563eb' : '#94a3b8'}" stroke-width="0.9" stroke-opacity="${(0.15 + 0.55 * s).toFixed(2)}"/>`;
      }
    }
  }
  let nodes = '';
  coords.forEach(layer => layer.forEach(nd => {
    const fill = nd.v > 0.06 ? `rgba(37,99,235,${(0.25 + 0.75 * Math.min(1, nd.v)).toFixed(2)})` : '#9ca3af';
    nodes += `<circle cx="${nd.x}" cy="${nd.y}" r="8.5" fill="${fill}" stroke="#1f2937" stroke-width="1.6"/>`;
  }));
  svg.innerHTML = hdr + edges + nodes;
}

async function updateQ2() {
  const x = parseFloat(document.getElementById('q2Slider').value);
  document.getElementById('q2XLbl').innerText = x.toFixed(2);
  const res = await fetch('/api/q2', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({x})
  }).then(r => r.json());

  const cv = document.getElementById('q2Canvas');
  const cx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  const padL = 38, padR = 18, padT = 22, padB = 26;
  cx.fillStyle = '#ffffff'; cx.fillRect(0, 0, W, H);
  const toX = v => padL + ((v + 2 * Math.PI) / (4 * Math.PI)) * (W - padL - padR);
  const toY = v => padT + ((1.25 - v) / 2.5) * (H - padT - padB);

  // Axes & labels
  cx.strokeStyle = '#e2e8f0'; cx.lineWidth = 1;
  [-1, 0, 1].forEach(yv => {
    cx.beginPath(); cx.moveTo(padL, toY(yv)); cx.lineTo(W - padR, toY(yv)); cx.stroke();
    cx.fillStyle = '#475569'; cx.font = '11px Segoe UI';
    cx.fillText(yv.toFixed(0), 12, toY(yv) + 4);
  });
  [[-2*Math.PI, '-2π'], [-Math.PI, '-π'], [0, '0'], [Math.PI, 'π'], [2*Math.PI, '2π']].forEach(([xv, lbl]) => {
    cx.beginPath(); cx.moveTo(toX(xv), padT); cx.lineTo(toX(xv), H - padB); cx.stroke();
    cx.fillStyle = '#475569'; cx.font = '11px Segoe UI';
    cx.fillText(lbl, toX(xv) - 8, H - 8);
  });

  // Ground Truth sin(x)
  cx.strokeStyle = '#16a34a'; cx.lineWidth = 2.2; cx.setLineDash([6, 4]);
  cx.beginPath();
  INIT.q2_curve.x.forEach((xv, i) => {
    const px = toX(xv), py = toY(INIT.q2_curve.y_true[i]);
    if (i === 0) cx.moveTo(px, py); else cx.lineTo(px, py);
  });
  cx.stroke(); cx.setLineDash([]);

  // MLP Prediction
  cx.strokeStyle = '#dc2626'; cx.lineWidth = 2.4;
  cx.beginPath();
  INIT.q2_curve.x.forEach((xv, i) => {
    const px = toX(xv), py = toY(INIT.q2_curve.y_pred[i]);
    if (i === 0) cx.moveTo(px, py); else cx.lineTo(px, py);
  });
  cx.stroke();

  cx.beginPath(); cx.arc(toX(x), toY(res.y_pred), 6.5, 0, Math.PI * 2);
  cx.fillStyle = '#2563eb'; cx.fill(); cx.strokeStyle = '#111827'; cx.lineWidth = 2; cx.stroke();

  drawStandaloneFcSvg('q2FcSvg', res.fc_layers, ['Input x', 'Hidden 1 (128)', 'Hidden 2 (128)', 'Output ŷ']);
  const err = Math.pow(res.y_pred - res.y_true, 2);
  document.getElementById('q2Badge').innerText = `sin(${x.toFixed(2)}) = ${res.y_true.toFixed(4)}  |  MLP = ${res.y_pred.toFixed(4)}`;
  document.getElementById('q2Stats').innerText =
    `x = ${x.toFixed(2)}  |  sin(x) = ${res.y_true.toFixed(4)}  |  f(x) = ${res.y_pred.toFixed(4)}  |  Sai số (ŷ − y)² = ${err.toFixed(6)}`;
}

// ============================================================================
// QUESTION 3: HANDWRITTEN DIGIT MLP (WITH HORIZONTAL CONNECTOR SYNC!)
// ============================================================================
function renderQ3Synced() {
  if (!lastQ3Data) return;
  const digitsLbl = ['Số 0','Số 1','Số 2','Số 3','Số 4','Số 5','Số 6','Số 7','Số 8','Số 9'];
  renderSyncedFcAndBars(
    'q3RowWrap', 'q3BotSvg', 'q3FcSvg', 'q3OutputBars',
    lastQ3Data.fc_layers, ['Input (784)', 'Hidden 1 (256)', 'Hidden 2 (128)', 'Logits (10)'],
    digitsLbl, lastQ3Data.probs, 1.0, 1.0
  );
}

async function loadQ3Sample(d) {
  currentQ3Digit = d;
  const pixels = INIT.samples[d];
  const cv = document.getElementById('q3Canvas');
  const cx = cv.getContext('2d');
  const tmp = document.createElement('canvas'); tmp.width = 28; tmp.height = 28;
  const tcx = tmp.getContext('2d');
  const img = tcx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const shade = Math.round(235 * (1 - pixels[i]));
    img.data[i*4] = pixels[i] > 0.02 ? shade : 219;
    img.data[i*4+1] = pixels[i] > 0.02 ? shade : 228;
    img.data[i*4+2] = pixels[i] > 0.02 ? shade : 243;
    img.data[i*4+3] = 255;
  }
  tcx.putImageData(img, 0, 0);
  cx.imageSmoothingEnabled = false; cx.drawImage(tmp, 0, 0, cv.width, cv.height);

  const bc = document.getElementById('q3Barcode');
  const bcx = bc.getContext('2d');
  bcx.fillStyle = '#dbe4f3'; bcx.fillRect(0, 0, bc.width, bc.height);
  for (let i = 0; i < bc.width; i++) {
    const v = pixels[Math.floor((i / bc.width) * 784)];
    if (v > 0.05) {
      const s = Math.round(255 * (1 - v));
      bcx.fillStyle = `rgb(${s},${s},${s})`;
      bcx.fillRect(i, 0, 1, bc.height);
    }
  }

  lastQ3Data = await fetch('/api/q3', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({pixels})
  }).then(r => r.json());
  renderQ3Synced();
}

// ============================================================================
// QUESTION 4: LANGUAGE IDENTIFICATION RNN (AUTO-SCALED ARROWS & SPACING)
// ============================================================================
let q4AnimTimer = null;
function setQ4Word(w) { document.getElementById('q4WordInput').value = w; runQ4(true); }

async function runQ4(animate) {
  if (q4AnimTimer) clearInterval(q4AnimTimer);
  const word = document.getElementById('q4WordInput').value.trim() || 'eternidad';
  const res = await fetch('/api/q4', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({word})
  }).then(r => r.json());

  let stepIdx = animate ? 0 : res.steps.length - 1;
  const renderStep = (idx) => {
    const st = res.steps[idx];
    const chars = res.chars;
    const W = 620, n = chars.length;
    const usableW = W - 95;
    const dx = n > 1 ? Math.min(64, usableW / (n - 1)) : 64;
    const r = Math.min(19, Math.max(13, dx * 0.31));
    const boxS = Math.round(r * 1.85);
    const xStart = n > 1 ? Math.max(36, (W - 55 - (n - 1) * dx) / 2) : W / 2 - 20;

    let svg = `<defs>
      <marker id="arrRnn" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
        <polygon points="0,0.5 7,3.5 0,6.5" fill="#1f2937"/>
      </marker>
    </defs>`;

    for (let i = 0; i < n; i++) {
      const cx = xStart + i * dx;
      const done = i <= idx;
      const isCur = i === idx;

      // Vertical arrow x_i -> h_{i+1}
      svg += `<line x1="${cx}" y1="${152 - boxS / 2}" x2="${cx}" y2="${78 + r + 3}" stroke="${done ? '#1f2937' : '#94a3b8'}" stroke-width="1.7" marker-end="url(#arrRnn)"/>`;

      // Input char box x_i
      svg += `<rect x="${cx - boxS / 2}" y="${152 - boxS / 2}" width="${boxS}" height="${boxS}" rx="3" fill="${isCur ? '#fef08a' : (done ? '#dbeafe' : '#f1f5f9')}" stroke="#1f2937" stroke-width="${isCur ? 2.3 : 1.5}"/>`;
      svg += `<text x="${cx}" y="${152 + 5}" text-anchor="middle" font-weight="800" font-size="${r > 15 ? 14 : 12}">${chars[i]}</text>`;
      svg += `<text x="${cx}" y="${152 + boxS / 2 + 16}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#475569">x${i}</text>`;

      // Hidden state circle h_{i+1}
      svg += `<circle cx="${cx}" cy="78" r="${r}" fill="${isCur ? '#dc2626' : (done ? '#2563eb' : '#cbd5e1')}" stroke="#1f2937" stroke-width="1.8"/>`;
      svg += `<text x="${cx}" y="82" text-anchor="middle" fill="${done ? '#fff' : '#334155'}" font-weight="800" font-size="${r > 15 ? 11 : 9.5}">h${i + 1}</text>`;

      // Horizontal recurrent arrow h_i -> h_{i+1}
      if (i > 0) {
        svg += `<line x1="${cx - dx + r + 2}" y1="78" x2="${cx - r - 4}" y2="78" stroke="${done ? '#1f2937' : '#94a3b8'}" stroke-width="1.8" marker-end="url(#arrRnn)"/>`;
      }
    }
    // Output projection arrow from final state h_L
    const lastX = xStart + (n - 1) * dx;
    svg += `<line x1="${lastX + r + 2}" y1="78" x2="${Math.min(W - 8, lastX + r + 42)}" y2="78" stroke="#16a34a" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#arrRnn)"/>`;
    svg += `<text x="${Math.min(W - 26, lastX + r + 22)}" y="66" text-anchor="middle" font-size="10" font-weight="800" fill="#166534">W_out</text>`;

    document.getElementById('q4RnnSvg').innerHTML = svg;
    document.getElementById('q4StepInfo').innerText =
      `Bước t = ${idx + 1}/${n}  |  Chuỗi đã đọc: "${st.prefix}"  |  Dự đoán tức thời: ${st.pred}`;
    renderSimpleBars('q4Bars', res.languages, st.probs);
  };

  renderStep(stepIdx);
  if (animate && res.steps.length > 1) {
    q4AnimTimer = setInterval(() => {
      stepIdx++;
      if (stepIdx >= res.steps.length) { clearInterval(q4AnimTimer); return; }
      renderStep(stepIdx);
    }, 360);
  }
}

// ============================================================================
// QUESTION 6 & 7: CAUSAL ATTENTION & CHARACTER-GPT
// ============================================================================
async function runQ67() {
  const prompt = document.getElementById('q67Prompt').value || 'ROMEO: ';
  const temperature = parseFloat(document.getElementById('q67Temp').value);
  const res = await fetch('/api/q67', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({prompt, temperature})
  }).then(r => r.json());

  const toks = res.tokens;
  let tbl = `<table class="clean-tbl"><tr><th style="width:48px;">Q \\ K</th>${toks.map(t => `<th>${t === ' ' ? '␣' : t}</th>`).join('')}</tr>`;
  res.attn.forEach((row, i) => {
    tbl += `<tr><th>${toks[i] === ' ' ? '␣' : toks[i]}</th>` + row.map((v, j) => {
      if (j > i) return `<td style="background:#e2e8f0; color:#94a3b8; font-weight:600;">-∞</td>`;
      const bg = `rgba(37, 99, 235, ${(0.1 + 0.85 * v).toFixed(2)})`;
      return `<td style="background:${bg}; color:${v > 0.52 ? '#fff' : '#111827'}; font-weight:700;">${(v * 100).toFixed(0)}%</td>`;
    }).join('') + `</tr>`;
  });
  tbl += `</table>`;
  document.getElementById('q6HeatmapWrap').innerHTML = tbl;
  renderSimpleBars('q7NextBars', res.top_chars.map(c => c === '\n' ? "'\\n'" : (c === ' ' ? "'␣'" : `'${c}'`)), res.top_probs);

  const full = res.generated;
  const pre = document.getElementById('q7GenText');
  let k = prompt.length;
  pre.innerText = full.slice(0, k);
  const timer = setInterval(() => {
    k += 5;
    pre.innerText = full.slice(0, k);
    if (k >= full.length) clearInterval(timer);
  }, 22);
}

// Boot on Q5 CNN Poster View
refreshQ5Backend(false);
</script>
</body>
</html>
""".replace("__INIT_JSON__", json.dumps(INIT_DATA, ensure_ascii=False))


class PosterRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        body = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/api/q5_cnn":
            pixels = np.array(data["pixels"], dtype=np.float32)
            img_28 = torch.from_numpy(pixels.reshape(28, 28))
            mode = data.get("kernel_mode", "sobel_x")
            k_list = PRESET_KERNELS.get(mode, PRESET_KERNELS["sobel_x"])
            k_tensor = torch.tensor(k_list, dtype=torch.float32)

            with torch.no_grad():
                conv_sel = models.Convolve(img_28, k_tensor).numpy()
                conv_relu = np.maximum(conv_sel, 0.0)
                conv_horiz = models.Convolve(img_28, torch.tensor(PRESET_KERNELS["sobel_y"])).numpy()
                conv_q5 = models.Convolve(img_28, q5_model.convolution_weights.data).numpy()

                flat_676 = torch.from_numpy(conv_q5.reshape(1, -1)).float()
                h1_q5 = F.relu(q5_model.linear1(flat_676))[0].numpy()
                logits_cnn = deep_cnn(torch.from_numpy(pixels.reshape(1, 784)).float())
                probs = torch.softmax(logits_cnn, dim=-1)[0].numpy()

            max_abs = float(np.max(np.abs(conv_sel))) if np.max(np.abs(conv_sel)) > 1e-6 else 1.0
            self._send_json({
                "kernel": k_list,
                "conv_26": conv_sel.flatten().round(3).tolist(),
                "conv_max_abs": round(max_abs, 4),
                "feature_maps": [
                    conv_sel.flatten().round(3).tolist(),
                    conv_relu.flatten().round(3).tolist(),
                    conv_horiz.flatten().round(3).tolist(),
                    conv_q5.flatten().round(3).tolist(),
                ],
                "fc_layers": [
                    pool_groups(conv_q5.flatten(), 8),
                    pool_groups(h1_q5, 10),
                    pool_groups(h1_q5[:64], 6),
                    probs.round(4).tolist(),
                ],
                "probs": probs.round(4).tolist(),
            })

        elif self.path == "/api/q1":
            x0, x1 = float(data["x0"]), float(data["x1"])
            pt = torch.tensor([[x0, x1, 1.0]], dtype=torch.float32)
            with torch.no_grad():
                score = float(q1_model(pt).item())
                pred = int(q1_model.get_prediction(pt))
                w = q1_model.get_weights().detach().flatten().numpy().round(4).tolist()
            self._send_json({"score": score, "pred": pred, "weights": w})

        elif self.path == "/api/q2":
            xv = float(data["x"])
            xt = torch.tensor([[xv]], dtype=torch.float32)
            with torch.no_grad():
                h1 = F.relu(q2_model.layer1(xt))[0].numpy()
                h2 = F.relu(q2_model.layer2(F.relu(q2_model.layer1(xt))))[0].numpy()
                yp = float(q2_model.layer3(torch.from_numpy(h2[None, :])).item())
            self._send_json({
                "y_pred": yp,
                "y_true": math.sin(xv),
                "fc_layers": [
                    [min(1.0, abs(xv) / (2 * math.pi))],
                    pool_groups(h1, 8),
                    pool_groups(h2, 8),
                    [min(1.0, abs(yp))],
                ],
            })

        elif self.path == "/api/q3":
            px = np.array(data["pixels"], dtype=np.float32)
            xt = torch.from_numpy(px.reshape(1, 784))
            with torch.no_grad():
                h1 = F.relu(q3_model.layer1(xt))[0].numpy()
                h2 = F.relu(q3_model.layer2(torch.from_numpy(h1[None, :])))[0].numpy()
                logits = q3_model.layer3(torch.from_numpy(h2[None, :]))
                probs = torch.softmax(logits, dim=-1)[0].numpy()
            self._send_json({
                "probs": probs.round(4).tolist(),
                "fc_layers": [
                    pool_groups(px, 9),
                    pool_groups(h1, 10),
                    pool_groups(h2, 7),
                    probs.round(4).tolist(),
                ],
            })

        elif self.path == "/api/q4":
            raw_w = data.get("word", "eternidad").lower()
            clean_chars = [c for c in raw_w if c in LANG_C2I][:10] or ["a"]
            eye = np.eye(len(LANG_CHARS), dtype=np.float32)
            xs_t = torch.from_numpy(np.array([eye[[LANG_C2I[c]]] for c in clean_chars]))
            steps = []
            with torch.no_grad():
                for k in range(1, len(clean_chars) + 1):
                    p_gru = torch.softmax(bigru_model(xs_t[:k]), dim=-1)[0].numpy()
                    steps.append({
                        "prefix": "".join(clean_chars[:k]),
                        "probs": p_gru.round(4).tolist(),
                        "pred": LANG_NAMES[int(np.argmax(p_gru))],
                    })
            self._send_json({"chars": clean_chars, "languages": LANG_NAMES, "steps": steps})

        elif self.path == "/api/q67":
            prompt = data.get("prompt", "ROMEO: ")[:10]
            temp = float(data.get("temperature", 0.75))
            clean_p = [c for c in prompt if c in GPT_C2I] or ["R"]
            p_ids = torch.tensor([[GPT_C2I[c] for c in clean_p]], dtype=torch.long)
            with torch.no_grad():
                logits = enh_gpt(p_ids)
                next_probs = torch.softmax(logits[0, -1, :] / max(0.1, temp), dim=-1).numpy()
                top_idx = np.argsort(next_probs)[::-1][:6]
                attn_mat = enh_gpt.blocks[-1].attn.last_attn[0].mean(dim=0).numpy()
                gen_ids = enh_gpt.generate(p_ids, max_new_tokens=220, temperature=temp, top_k=20)[0].tolist()
            self._send_json({
                "tokens": clean_p,
                "attn": attn_mat.round(4).tolist(),
                "top_chars": [GPT_I2C[int(i)] for i in top_idx],
                "top_probs": [round(float(next_probs[int(i)]), 4) for i in top_idx],
                "generated": "".join([GPT_I2C[i] for i in gen_ids]),
            })


LabRequestHandler = PosterRequestHandler

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    server = HTTPServer(("127.0.0.1", port), PosterRequestHandler)
    url = f"http://127.0.0.1:{port}"
    print("=" * 72)
    print(f"  CS 188 Project 5 Visual Architecture Explorer đang chạy tại: {url}")
    print("  Nhấn Ctrl+C để dừng server.")
    print("=" * 72)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng server.")
