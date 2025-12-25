import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import os

# ---------------------------------------------------------
# 1. VERİ HAZIRLIĞI (DATA PREPARATION)
# ---------------------------------------------------------
print("--- Veri Hazırlığı Başlıyor ---")

# Dosya yollarını ayarla
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(BASE_DIR, '..', 'data', 'PJME_hourly.csv')

if os.path.exists(csv_file):
    print(f"{csv_file} bulundu. Gerçek veri kullanılıyor.")
    df = pd.read_csv(csv_file)
    # PJME dosyasında tarih ve 'PJME_MW' sütunları olur.
    # Veriyi tarihe göre sıralayalım
    df = df.set_index('Datetime')
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    data = df['PJME_MW'].values.reshape(-1, 1)
else:
    print(f"UYARI: {csv_file} bulunamadı. Simüle edilmiş veri (Dummy Data) oluşturuluyor...")
    # 5 yıllık saatlik veri (yaklaşık 43,000 satır)
    hours = np.arange(24 * 365 * 5)
    # Günlük + Haftalık + Mevsimsel döngüler
    daily = 10 * np.sin(hours * 2 * np.pi / 24)
    weekly = 5 * np.sin(hours * 2 * np.pi / (24 * 7))
    seasonal = 20 * np.cos(hours * 2 * np.pi / (24 * 365))
    noise = np.random.normal(0, 2, len(hours))
    # Ortalama yük 300 MW olsun
    load = 300 + daily + weekly + seasonal + noise
    data = load.reshape(-1, 1)

# Normalizasyon (0 ile 1 arasına sıkıştırma)
scaler = MinMaxScaler(feature_range=(0, 1))
data_normalized = scaler.fit_transform(data)

# Veriyi Eğitim ve Test olarak ayırma (%80 Eğitim, %20 Test)
train_size = int(len(data_normalized) * 0.8)
test_size = len(data_normalized) - train_size
train_data = data_normalized[0:train_size, :]
test_data = data_normalized[train_size:len(data_normalized), :]

print(f"Toplam Veri: {len(data)}, Eğitim: {len(train_data)}, Test: {len(test_data)}")

# Veriyi LSTM formatına dönüştürme fonksiyonu
# seq_length: Kaç saat geriye bakarak tahmin yapacağı (Örn: 24 saat)
def create_dataset(dataset, look_back=24):
    X, Y = [], []
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), 0]
        X.append(a)
        Y.append(dataset[i + look_back, 0]) # Bir sonraki adımı tahmin et
    return np.array(X), np.array(Y)

look_back = 24 # Son 24 saate bak, gelecek 1 saati tahmin et
X_train, y_train = create_dataset(train_data, look_back)
X_test, y_test = create_dataset(test_data, look_back)

# Tensor'a çevirme
X_train = torch.FloatTensor(X_train).unsqueeze(-1) # [Batch, Seq, Feature]
y_train = torch.FloatTensor(y_train).unsqueeze(-1)
X_test = torch.FloatTensor(X_test).unsqueeze(-1)
y_test = torch.FloatTensor(y_test).unsqueeze(-1)

# DataLoader oluşturma
batch_size = 64
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# ---------------------------------------------------------
# 2. MODEL MİMARİSİ (LSTM MODEL)
# ---------------------------------------------------------
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=100, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        # batch_first=True -> (batch, seq, feature)
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # LSTM katmanı
        # out shape: (batch, seq_len, hidden_size)
        out, _ = self.lstm(x)

        # Sadece son zaman adımının çıktısını alıyoruz
        out = out[:, -1, :]

        # Fully Connected katmanı
        out = self.fc(out)
        return out

model = LSTMModel()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ---------------------------------------------------------
# 3. MODEL EĞİTİMİ (TRAINING)
# ---------------------------------------------------------
print("\n--- Model Eğitimi Başlıyor ---")
epochs = 1 # Hızlı test için 1 epoch
hist = []

for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    for batch_X, batch_y in train_loader:
        # Forward pass
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        # Backward pass ve optimizasyon
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    hist.append(avg_loss)

    if (epoch+1) % 5 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}')

# Modeli Kaydetme
model_save_path = os.path.join(BASE_DIR, "lstm_energy_model.pth")
torch.save(model.state_dict(), model_save_path)
print(f"Model '{model_save_path}' olarak kaydedildi.")

# ---------------------------------------------------------
# 4. DEĞERLENDİRME VE GÖRSELLEŞTİRME
# ---------------------------------------------------------
model.eval()
with torch.no_grad():
    test_predict = model(X_test)

# Tahminleri ve gerçek değerleri geri dönüştür (Inverse Transform)
test_predict_inv = scaler.inverse_transform(test_predict.numpy())
y_test_inv = scaler.inverse_transform(y_test.numpy())

# Grafik Çiz
plt.figure(figsize=(12, 6))
plt.plot(y_test_inv[:200], label='Gerçek Tüketim (Real)', color='blue') # İlk 200 saati göster
plt.plot(test_predict_inv[:200], label='Tahmin (Prediction)', color='red', linestyle='--')
plt.title('LSTM Enerji Tüketim Tahmini (İlk 200 Saat)')
plt.xlabel('Saat')
plt.ylabel('MW Tüketim')
plt.legend()
plot_save_path = os.path.join(BASE_DIR, '..', 'reports', 'tahmin_sonucu.png')
plt.savefig(plot_save_path)
print(f"Grafik '{plot_save_path}' olarak kaydedildi.")
