import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
from torchsummary import summary
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

data_df = pd.read_csv(r"C:\Users\Benhur Lee\OneDrive\Desktop\pytorch\riceClassification.csv")
data_df.dropna(inplace=True)
data_df.drop(['id'], axis=1, inplace=True)

# Normalize
for column in data_df.columns:
    data_df[column] = data_df[column] / data_df[column].max()

x = np.array(data_df.iloc[:, :-1])
y = np.array(data_df.iloc[:, -1])

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3)
x_test, x_val, y_test, y_val = train_test_split(x_test, y_test, test_size=0.5)

class RiceDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32).to(device)
        self.y = torch.tensor(y, dtype=torch.float32).to(device)
    def __len__(self): return len(self.x)
    def __getitem__(self, idx): return self.x[idx], self.y[idx]

train_dataloader = DataLoader(RiceDataset(x_train, y_train), batch_size=32, shuffle=True)
val_dataloader = DataLoader(RiceDataset(x_val, y_val), batch_size=32, shuffle=False)
test_dataloader = DataLoader(RiceDataset(x_test, y_test), batch_size=32, shuffle=False)

HIDDEN_NEURONS = 10

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.input_layer = nn.Linear(x.shape[1], HIDDEN_NEURONS)
        self.linear = nn.Linear(HIDDEN_NEURONS, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        x = torch.relu(self.input_layer(x))
        x = self.linear(x)
        return self.sigmoid(x)

model = MyModel().to(device)
summary(model, (x.shape[1],))

criterion = nn.BCELoss()
optimizer = Adam(model.parameters(), lr=1e-3)

epochs = 10
total_loss_train_plot, total_loss_validation_plot = [], []
total_acc_train_plot, total_acc_validation_plot = [], []

for epoch in range(epochs):
    total_acc_train = total_loss_train = 0
    model.train()
    for inputs, labels in train_dataloader:
        preds = model(inputs).squeeze()
        loss = criterion(preds, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss_train += loss.item()
        acc = ((preds.round() == labels).sum().item())
        total_acc_train += acc

    model.eval()
    total_acc_val = total_loss_val = 0
    with torch.no_grad():
        for inputs, labels in val_dataloader:
            preds = model(inputs).squeeze()
            loss = criterion(preds, labels)
            total_loss_val += loss.item()
            acc = ((preds.round() == labels).sum().item())
            total_acc_val += acc

    total_loss_train_plot.append(total_loss_train)
    total_loss_validation_plot.append(total_loss_val)
    total_acc_train_plot.append(100 * total_acc_train / len(train_dataloader.dataset))
    total_acc_validation_plot.append(100 * total_acc_val / len(val_dataloader.dataset))

    print(f"Epoch {epoch+1}: Train Loss={total_loss_train:.4f}, Val Loss={total_loss_val:.4f}, "
          f"Train Acc={total_acc_train_plot[-1]:.2f}%, Val Acc={total_acc_validation_plot[-1]:.2f}%")

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(total_loss_train_plot, label='Train Loss')
plt.plot(total_loss_validation_plot, label='Val Loss')
plt.legend(); plt.title('Loss')

plt.subplot(1,2,2)
plt.plot(total_acc_train_plot, label='Train Acc')
plt.plot(total_acc_validation_plot, label='Val Acc')
plt.legend(); plt.title('Accuracy')
plt.show()
