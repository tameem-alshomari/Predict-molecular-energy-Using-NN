import torch
import torch.nn as nn
from preprocess import load_data
import pickle
import matplotlib.pyplot as plt

FEATURES = ["mu", "alpha", "homo", "lumo", "zpve"]

# Load
X, y = load_data()

X = torch.tensor(X)
y = torch.tensor(y).view(-1, 1)

perm = torch.randperm(len(X))
X = X[perm]
y = y[perm]

# Split
split1 = int(0.7 * len(X))
split2 = int(0.85 * len(X))

X_train, X_val, X_test = X[:split1], X[split1:split2], X[split2:]
y_train, y_val, y_test = y[:split1], y[split1:split2], y[split2:]

# Normalize using TRAIN ONLY
X_mean = X_train.mean(dim=0)
X_std = X_train.std(dim=0)

y_mean = y_train.mean()
y_std = y_train.std()

X_train = (X_train - X_mean) / X_std
X_val   = (X_val - X_mean) / X_std
X_test  = (X_test - X_mean) / X_std

y_train = (y_train - y_mean) / y_std
y_val   = (y_val - y_mean) / y_std
y_test  = (y_test - y_mean) / y_std

# Model
model = nn.Sequential(
    nn.Linear(len(FEATURES), 128),
    nn.ReLU(),
    nn.BatchNorm1d(128),
    nn.Dropout(0.2),

    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Dropout(0.2),

    nn.Linear(64, 32),
    nn.ReLU(),

    nn.Linear(32, 1)
)

#loss_fn = nn.MSELoss()
loss_fn = nn.L1Loss()
#optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0005,
    weight_decay=1e-5   # ← regularization
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    patience=3,
    factor=0.5
)

# Early stopping
best_loss = float("inf")
patience = 5
counter = 0

# Training
for epoch in range(200):
    model.train()
    pred = model(X_train)
    loss = loss_fn(pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Validation
    model.eval()
    with torch.no_grad():
        val_pred = model(X_val)
        val_loss = loss_fn(val_pred, y_val)

    print(f"Epoch {epoch+1}, Train: {loss.item():.4f}, Val: {val_loss.item():.4f}")

    # Early stopping
    if val_loss < best_loss:
        best_loss = val_loss
        counter = 0
        torch.save(model.state_dict(), "best_model.pth")
    else:
        counter += 1

    if counter >= patience:
        print("Early stopping")
        break
    
    scheduler.step(val_loss)

# Load best model
model.load_state_dict(torch.load("best_model.pth"))

# Test
model.eval()
with torch.no_grad():
    test_pred = model(X_test)
    test_loss = loss_fn(test_pred, y_test)

print("Test Loss:", test_loss.item())

# Convert back to real units
test_pred_real = test_pred * y_std + y_mean
y_test_real = y_test * y_std + y_mean

mae = torch.mean(torch.abs(test_pred_real - y_test_real))
print("Test MAE (real units):", mae.item())

val_pred_real = val_pred * y_std + y_mean
y_val_real = y_val * y_std + y_mean

val_mae = torch.mean(torch.abs(val_pred_real - y_val_real))
print(f"Val MAE: {val_mae.item():.4f}")

# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump((X_mean, X_std, y_mean, y_std), f)


plt.figure()
plt.scatter(y_test_real.numpy(), test_pred_real.numpy(), alpha=0.5)

# Perfect prediction line
min_val = y_test_real.min()
max_val = y_test_real.max()
plt.plot([min_val, max_val], [min_val, max_val])

plt.xlabel("True Energy")
plt.ylabel("Predicted Energy")
plt.title("Prediction vs Reality")
plt.show()    