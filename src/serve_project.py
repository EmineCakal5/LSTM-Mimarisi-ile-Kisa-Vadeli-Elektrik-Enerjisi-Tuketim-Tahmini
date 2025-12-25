import gradio as gr
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import os

# --- 1. AYARLAR VE MODEL TANIMI ---
# (Eğitim dosyasındaki sınıfın aynısı buradada olmalı)
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=100, output_size=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

# --- 2. MODELİ VE VERİYİ YÜKLE ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "lstm_energy_model.pth")
csv_file = os.path.join(BASE_DIR, '..', 'data', 'PJME_hourly.csv')

# Model yükle
model = LSTMModel()
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    print("Model başarıyla yüklendi.")
else:
    print("UYARI: Model dosyası bulunamadı! Önce train_project.py'yi çalıştırın.")

model.eval()

# Veri yükle (Eğitimdeki mantığın aynısı)
test_dates = None

if os.path.exists(csv_file):
    df = pd.read_csv(csv_file)
    df = df.set_index('Datetime')
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    data = df['PJME_MW'].values.reshape(-1, 1)
    all_dates = df.index
else:
    # Simüle edilmiş veri (Dosya yoksa hata vermesin diye)
    hours = np.arange(24 * 365 * 5)
    daily = 10 * np.sin(hours * 2 * np.pi / 24)
    data = (300 + daily).reshape(-1, 1)
    # Simüle edilmiş tarihler
    all_dates = pd.date_range(end=pd.Timestamp.now(), periods=len(data), freq='h')

# Normalizasyon
scaler = MinMaxScaler(feature_range=(0, 1))
data_normalized = scaler.fit_transform(data)

# Test verisini ayır (Son %20)
train_size = int(len(data_normalized) * 0.8)
test_data = data_normalized[train_size:len(data_normalized), :]
test_dates = all_dates[train_size:len(data_normalized)]

# --- 3. TAHMİN VE GRAFİK FONKSİYONU ---
def predict_energy(scenario_type):
    # Rastgele bir başlangıç noktası seç (Test verisinden)
    # Son 24 saati alıp, 25. saati tahmin edeceğiz
    rand_idx = np.random.randint(0, len(test_data) - 25)

    # Girdi: 24 saatlik veri
    input_seq = test_data[rand_idx : rand_idx + 24]
    real_value_norm = test_data[rand_idx + 24] # Gerçekleşen değer

    # Tarih bilgisini al
    target_date = test_dates[rand_idx + 24]
    date_str = pd.to_datetime(target_date).strftime('%d.%m.%Y %H:%M')

    # Modele ver
    input_tensor = torch.FloatTensor(input_seq).unsqueeze(0) # [1, 24, 1]
    with torch.no_grad():
        pred_norm = model(input_tensor).item()

    # Değerleri geri dönüştür (MW cinsine)
    input_mw = scaler.inverse_transform(input_seq).flatten()
    real_mw = scaler.inverse_transform(real_value_norm.reshape(-1, 1)).item()
    pred_mw = scaler.inverse_transform(np.array([[pred_norm]])).item()

    # Hata oranı
    error = abs(real_mw - pred_mw)
    percentage_error = (error / real_mw) * 100

    # --- GRAFİK ÇİZ ---
    fig, ax = plt.subplots(figsize=(10, 5))

    # Geçmiş 24 saat
    x_axis = np.arange(1, 25)
    ax.plot(x_axis, input_mw, label='Son 24 Saat Tüketimi', marker='o', color='gray')

    # Gerçek vs Tahmin (25. Saat)
    ax.scatter(25, real_mw, color='green', s=150, label=f'Gerçek: {int(real_mw)} MW', zorder=5)
    ax.scatter(25, pred_mw, color='red', s=150, marker='x', label=f'Tahmin: {int(pred_mw)} MW', zorder=5)

    # Görsellik
    ax.set_title(f"Enerji Tüketim Tahmini ({date_str})\nHata Payı: %{percentage_error:.2f}")
    ax.set_xlabel("Zaman (Saat)")
    ax.set_ylabel("Enerji (MW)")
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()

    result_text = (
        f"📊 Analiz Sonucu:\n"
        f"--------------------------\n"
        f"Tarih: {date_str}\n"
        f"Gerçek Değer: {real_mw:.2f} MW\n"
        f"Model Tahmini: {pred_mw:.2f} MW\n"
        f"Fark (Hata): {error:.2f} MW\n"
        f"Başarı Oranı: %{100 - percentage_error:.2f}"
    )

    return fig, result_text

# --- 4. ARAYÜZ BAŞLAT ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # ⚡ Akıllı Enerji Talep Tahmin Sistemi
    Bu arayüz, eğitilen **LSTM (Long Short-Term Memory)** modelini kullanarak PJM bölgesi için enerji tüketim tahminleri yapar.
    """)

    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            gr.Markdown("### ⚙️ Kontrol Paneli")
            input_radio = gr.Radio(
                ["Rastgele Test Verisi Getir"],
                label="Senaryo Seçimi",
                value="Rastgele Test Verisi Getir"
            )
            btn = gr.Button("🚀 Tahmin Et", variant="primary")

            gr.Markdown("### 📝 Sonuçlar")
            output_text = gr.Textbox(
                label="Detaylı Analiz Raporu",
                lines=10,
                placeholder="Tahmin sonuçları burada görünecek...",
                interactive=False
            )

        with gr.Column(scale=3):
            output_plot = gr.Plot(label="Zaman Serisi Grafiği")

    btn.click(fn=predict_energy, inputs=input_radio, outputs=[output_plot, output_text])

demo.launch(share=False)
