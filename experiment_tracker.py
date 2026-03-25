import itertools
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import time
import json
import matplotlib.pyplot as plt


# ─── Model ─────────────────────────

class HousingModel(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.layer1 = nn.Linear(5, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x


# ─── Load & Prepare Data ─────────────────────────────────────

df = pd.read_csv('data/housing.csv')

feature_cols = ['area_sqm', 'bedrooms', 'floor', 'age_years', 'distance_to_center_km']
X = df[feature_cols]
y = df[['price_jod']]

X_mean = X.mean()
X_std = X.std()
X_scaled = (X - X_mean) / X_std

X_tensor = torch.tensor(X_scaled.values, dtype=torch.float32)
y_tensor = torch.tensor(y.values, dtype=torch.float32)


# ─── Experiment Configs ─────────────────────────────────────

learning_rates = [0.0001, 0.001, 0.01, 0.1]
hidden_sizes = [16, 32, 64]
num_epochs_list = [50, 100, 150]

configs = list(itertools.product(
    learning_rates,
    hidden_sizes,
    num_epochs_list
))

experiment_configs = []

for lr, hs, ep in configs:
    experiment_configs.append({
        "learning_rate": lr,
        "hidden_size": hs,
        "num_epochs": ep
    })

print(f"Total experiments: {len(experiment_configs)}")


# ─── Run Experiments ─────────────────────────────────────

results = []

for config in experiment_configs:

    print(f"Running: {config}")

    lr = config["learning_rate"]
    hidden_size = config["hidden_size"]
    epochs = config["num_epochs"]

    start_time = time.time()

    torch.manual_seed(42)
    indices = torch.randperm(len(X_tensor))

    X_shuffled = X_tensor[indices]
    y_shuffled = y_tensor[indices]

    split = int(0.8 * len(X_tensor))

    X_train, X_test = X_shuffled[:split], X_shuffled[split:]
    y_train, y_test = y_shuffled[:split], y_shuffled[split:]

    model = HousingModel(hidden_size)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    # training
    for epoch in range(epochs):
        preds = model(X_train)
        loss = loss_fn(preds, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # evaluation
    with torch.no_grad():
        test_preds = model(X_test).numpy().flatten()
        test_actual = y_test.numpy().flatten()

    mae = np.mean(np.abs(test_actual - test_preds))

    ss_res = np.sum((test_actual - test_preds) ** 2)
    ss_tot = np.sum((test_actual - np.mean(test_actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    end_time = time.time()

    results.append({
        "config": config,
        "mae": float(mae),
        "r2": float(r2),
        "train_loss": float(loss.item()),
        "time": end_time - start_time
    })


# ─── Save Results ─────────────────────────────────────

with open("experiments.json", "w") as f:
    json.dump(results, f, indent=4)

print("Saved experiments.json")


# ─── Leaderboard ─────────────────────

sorted_results = sorted(results, key=lambda x: x["mae"])

print("\nTop 10 Experiments:")
print("Rank | LR | Hidden | Epochs | MAE | R2 | Time")

for i, res in enumerate(sorted_results[:10]):
    config = res["config"]
    print(f"{i+1:4d} | {config['learning_rate']:.4f} | {config['hidden_size']:6d} | {config['num_epochs']:6d} | {res['mae']:.2f} | {res['r2']:.3f} | {res['time']:.2f}")


# ─── Visualization ─────────────────────

lrs = [res["config"]["learning_rate"] for res in results]
maes = [res["mae"] for res in results]

plt.figure()
plt.scatter(lrs, maes)

plt.xlabel("Learning Rate")
plt.ylabel("MAE")
plt.title("MAE vs Learning Rate")

plt.savefig("experiment_summary.png")
print("Saved experiment_summary.png")