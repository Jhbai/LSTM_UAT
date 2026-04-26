import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

class UAT_LSTM_Forecaster(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, input_dim: int = 3, hidden_dim: int = 64):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.encoder_cell = nn.LSTMCell(input_dim, hidden_dim)
        self.decoder_cell = nn.LSTMCell(input_dim, hidden_dim)

        self.uat_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, input_dim)
        )

    def forward(self, X):
        batch_size = X.size(0)
        device = X.device

        hx = torch.zeros(batch_size, self.hidden_dim, device=device)
        cx = torch.zeros(batch_size, self.hidden_dim, device=device)

        for t in range(self.seq_len):
            hx, cx = self.encoder_cell(X[:, t, :], (hx, cx))

        outputs = torch.zeros(batch_size, self.pred_len, self.input_dim, device=device)
        decoder_input = X[:, -1, :]

        for t in range(self.pred_len):
            hx, cx = self.decoder_cell(decoder_input, (hx, cx))
            prediction = self.uat_mlp(hx)
            outputs[:, t, :] = prediction
            decoder_input = prediction

        return outputs

    def fit(self, X, y, teacher_force_ratio: float, epochs: int):
        super().train(mode=True)
        dataset = TensorDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
        optimizer = optim.Adam(self.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        device = X.device

        for epoch in range(epochs):
            for batch_x, batch_y in dataloader:
                optimizer.zero_grad()
                batch_size = batch_x.size(0)

                hx = torch.zeros(batch_size, self.hidden_dim, device=device)
                cx = torch.zeros(batch_size, self.hidden_dim, device=device)

                for t in range(self.seq_len):
                    hx, cx = self.encoder_cell(batch_x[:, t, :], (hx, cx))

                outputs = torch.zeros(batch_size, self.pred_len, self.input_dim, device=device)
                decoder_input = batch_x[:, -1, :]

                for t in range(self.pred_len):
                    hx, cx = self.decoder_cell(decoder_input, (hx, cx))
                    prediction = self.uat_mlp(hx)
                    outputs[:, t, :] = prediction

                    if torch.rand(1).item() < teacher_force_ratio:
                        decoder_input = batch_y[:, t, :]
                    else:
                        decoder_input = prediction

                loss = criterion(outputs, batch_y)
                loss.backward()
                print("Epoch [{}/{}], Loss: {:.4f}".format(epoch + 1, epochs, loss.item()))
                optimizer.step()

def data_gen(length: int):
    return np.random.randn(length, 3)

def preprocessing(series: np.ndarray, seq_len: int = 10, pred_len: int = 5):
    X, y = [], []
    n = len(series)
    for i in range(n - seq_len - pred_len + 1):
        X.append(series[i : i + seq_len])
        y.append(series[i + seq_len : i + seq_len + pred_len])
    
    x_tensor = torch.tensor(np.array(X), dtype=torch.float32)
    y_tensor = torch.tensor(np.array(y), dtype=torch.float32)
    return x_tensor, y_tensor

if __name__ == "__main__":
    seq_len = 10
    pred_len = 5
    data = data_gen(1000)
    X, y = preprocessing(data, seq_len, pred_len)
    
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    model = UAT_LSTM_Forecaster(seq_len, pred_len, hidden_dim = 512)
    model.fit(X_train, y_train, teacher_force_ratio=0.5, epochs=500)
    
    model.eval()
    with torch.no_grad():
        test_input = X_test[0:1]
        prediction = model(test_input)
        
    true_val = y_test[0].numpy()
    pred_val = prediction[0].numpy()
    
    plt.figure(figsize=(10, 6))
    plt.plot(true_val[:, 0], label='True', marker='o')
    plt.plot(pred_val[:, 0], label='Predict', marker='x')
    plt.title('Prediction Result')
    plt.xlabel('Time Step')
    plt.ylabel('Value')
    plt.legend()
    plt.savefig('prediction_result.png')
