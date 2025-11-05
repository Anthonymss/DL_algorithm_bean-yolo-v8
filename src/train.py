from ultralytics import YOLO
from pathlib import Path
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import shutil

# ===================================================
# ⚙️ CONFIG
# ===================================================
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_NAME = "yolov8m.pt"
EPOCHS = 50
BATCH_SIZE = 8
IMG_SIZE = 640
RUN_NAME = "bean_detector_full"
PROJECT = OUTPUT_DIR

# ===================================================
# 🧠 TRAIN
# ===================================================
print(f"[INFO] Iniciando entrenamiento de {MODEL_NAME}...")
model = YOLO(MODEL_NAME)

results = model.train(
    data="data.yaml",  # ya relativo
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    name=RUN_NAME,
    project=str(PROJECT),
    device=0,
    pretrained=True,
    optimizer="AdamW",
    lr0=0.001,
    momentum=0.937,
    weight_decay=0.0005,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=5,
    translate=0.1,
    scale=0.5,
    shear=0.1,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.2,
)

# ===================================================
# 📊 MÉTRICAS
# ===================================================
results_dir = Path(model.trainer.save_dir)
metrics_csv = results_dir / "results.csv"
if metrics_csv.exists():
    df = pd.read_csv(metrics_csv)
    df.to_csv(OUTPUT_DIR / "train_metrics.csv", index=False)
    print(f"[INFO] Métricas guardadas en {OUTPUT_DIR/'train_metrics.csv'}")

# Graficar métricas importantes
def plot_metric(df, metric, save_path):
    plt.figure()
    plt.plot(df["epoch"], df[metric], label=metric)
    plt.xlabel("Época")
    plt.ylabel(metric)
    plt.title(metric)
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

for metric in ["train/box_loss", "metrics/mAP50(B)", "metrics/F1(B)", "metrics/precision(B)", "metrics/recall(B)"]:
    if metric in df.columns:
        plot_metric(df, metric, OUTPUT_DIR / f"{metric.replace('/', '_')}.png")

# ===================================================
# 🧩 TEST FINAL
# ===================================================
test_results = model.val(split="test", plots=True, save_json=True)
pd.DataFrame([test_results.results_dict]).to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)

# ===================================================
# 💾 GUARDAR MODELOS Y CONFIG
# ===================================================
best_model = Path(model.trainer.best)
shutil.copy(best_model, OUTPUT_DIR / "best_model.pt")

config = {
    "model": MODEL_NAME,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "img_size": IMG_SIZE,
    "optimizer": "AdamW",
}
with open(OUTPUT_DIR / "config_used.json", "w") as f:
    json.dump(config, f, indent=4)

print(f"\n✅ Entrenamiento completado. Todo guardado en {OUTPUT_DIR}")
