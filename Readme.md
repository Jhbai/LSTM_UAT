# UAT-LSTM Forecaster

這是一個基於 PyTorch 實作的時間序列預測模型，採用 **Encoder-Decoder LSTM** 架構，並在輸出端結合 MLP (Multi-Layer Perceptron) 來提升預測能力。

## 🚀 功能描述

本專案實作了一個名為 `UAT_LSTM_Forecaster` 的模型，能夠根據過去一段時間的數據 (`seq_len`) 預測未來一段時間的數據 (`pred_len`)。模型在訓練過程中使用了 **Teacher Forcing** 技術，以加速收斂並提高預測穩定性。

## 🛠 操作說明

### 1. 環境需求
請確保您的環境中已安裝以下 Python 函式庫：
- `torch`
- `numpy`
- `matplotlib`

您可以使用 pip 安裝：
```bash
pip install torch numpy matplotlib
```

### 2. 執行程式
直接執行 `main.py` 即可開始訓練與測試：
```bash
python main.py
```

### 3. 執行流程
1. **數據生成**：程式會自動生成隨機的正態分佈數據作為測試。
2. **預處理**：將數據切分為滑動視窗 (Sliding Window)，產生輸入序列 $\text{X}$ 與目標序列 $\text{y}$。
3. **模型訓練**：使用 Adam 優化器與 MSE 損失函數進行訓練（預設 500 個 Epoch）。
4. **結果輸出**：
   - 控制台會印出每個 Epoch 的 Loss。
   - 執行完畢後會產生一張 `prediction_result.png` 圖片，展示真實值 (True) 與預測值 (Predict) 的對比。

## 📊 Data Shape 維度說明

本模型處理的數據維度如下：

| 變數 | 維度 (Shape) | 說明 | 範例 (根據程式碼) |
| :--- | :--- | :--- | :--- |
| **原始數據** | `(length, input_dim)` | 總時間步長 $\times$ 特徵維度 | `(1000, 3)` |
| **輸入 $\text{X}$** | `(batch_size, seq_len, input_dim)` | 批次大小 $\times$ 歷史長度 $\times$ 特徵維度 | `(32, 10, 3)` |
| **目標 $\text{y}$** | `(batch_size, pred_len, input_dim)` | 批次大小 $\times$ 預測長度 $\times$ 特徵維度 | `(32, 5, 3)` |
| **模型輸出** | `(batch_size, pred_len, input_dim)` | 與目標 $\text{y}$ 的維度一致 | `(32, 5, 3)` |

### 參數定義：
- `seq_len`: 用於預測的歷史時間步長 (例如：10)。
- `pred_len`: 想要預測的未來時間步長 (例如：5)。
- `input_dim`: 每個時間步的特徵數量 (例如：3)。
- `hidden_dim`: LSTM 隱藏層的維度 (例如：512)。

## 🛠 如何在其他程式中使用 (Integration Tutorial)

如果您想在自己的腳本中調用此模型進行數據預測，可以參考以下範例：

```python
import torch
from main import UAT_LSTM_Forecaster, preprocessing, data_gen

# 1. 準備參數
seq_len = 10
pred_len = 5
input_dim = 3
hidden_dim = 512

# 2. 準備數據 (以隨機數據為例，您可以替換為自己的 numpy 陣列)
data = data_gen(1000)  # 產生 (1000, 3) 的數據
X, y = preprocessing(data, seq_len, pred_len)

# 分割訓練集與測試集
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 3. 初始化模型
model = UAT_LSTM_Forecaster(seq_len, pred_len, input_dim=input_dim, hidden_dim=hidden_dim)

# 4. 訓練模型
# teacher_force_ratio: 教師強迫比例 (0.0 ~ 1.0)
model.fit(X_train, y_train, teacher_force_ratio=0.5, epochs=100)

# 5. 進行預測
model.eval()
with torch.no_grad():
    # 取一筆測試數據 (維度需為 [batch_size, seq_len, input_dim])
    test_input = X_test[0:1] 
    prediction = model(test_input)

print("預測結果維度:", prediction.shape) # 應為 [1, pred_len, input_dim]
```

## 🏗 模型架構
- **Encoder**: 使用 `LSTMCell` 逐步處理輸入序列，將歷史資訊壓縮至隱藏狀態 (Hidden State)。
- **Decoder**: 使用 `LSTMCell` 結合 Encoder 的狀態，逐步生成預測值。
- **UAT-MLP**: 一個簡單的全連接網路 (`Linear` $\rightarrow$ `ReLU` $\rightarrow$ `Linear`)，將 LSTM 的隱藏狀態映射回 `input_dim` 的預測空間。