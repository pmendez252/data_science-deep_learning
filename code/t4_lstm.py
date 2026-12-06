from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset
import matplotlib.pyplot as plt


class FitbitTimeSeriesDataset(Dataset):
    def __init__(self, data, sequence_length=24):
        self.data = data
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.data)

    @property
    def features(self):
      _feats = []
      for i in range(self.sequence_length):
          _feats.extend([
              f'StepTotal_t{i}',
              f'Calories_t{i}',
              f'TotalIntensity_t{i}',
              f'mean_t{i}'
          ])
      return _feats

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # Extract features for each time step
        sequence = []
        for i in range(self.sequence_length):
            features = [
                row[f'StepTotal_t{i}'],
                row[f'Calories_t{i}'],
                row[f'TotalIntensity_t{i}'],
                row[f'mean_t{i}']
            ]
            sequence.append(features)

        # Target is the next heart rate
        target = row['next_heart_rate']

        return torch.FloatTensor(sequence), torch.FloatTensor([target])


class LSTMHeartRatePredictor(nn.Module):
    """
   LSTM for heart rate prediction

    Multi-layer LSTM for sequence processing
    Dropout for regularization
    Can predict next time step's heart rate
    Takes multiple features as input
    """
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(LSTMHeartRatePredictor, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.rnn = nn.LSTM(input_size, self.hidden_size, self.num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)


    def forward(self, x, hidden=None):
        out, hidden = self.rnn(x, hidden)
        last_out = out[:, -1, :]
        prediction = self.fc(last_out)
        return prediction, hidden


def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, num_epochs=10):
  train_losses = []
  val_losses = []
  best_val_loss = float("inf")
  best_state = deepcopy(model.state_dict())
  for epoch in range(num_epochs):
    model.train()
    epoch_train_loss = 0

    for batch_X, batch_y in train_loader:
      optimizer.zero_grad()
      outputs, _ = model(batch_X)
      loss = criterion(outputs, batch_y)
      loss.backward()
      optimizer.step()
      epoch_train_loss += loss.item() * batch_X.size(0)

    avg_train_loss = epoch_train_loss / len(train_loader.dataset)
    train_losses.append(avg_train_loss)

    # VALIDATION
    model.eval()
    epoch_val_loss = 0

    with torch.no_grad():
      for batch_X, batch_y in val_loader:
        predictions, _ = model(batch_X)
        loss = criterion(predictions, batch_y)
        epoch_val_loss += loss.item() * batch_X.size(0)

    avg_val_loss = epoch_val_loss / len(val_loader.dataset)
    val_losses.append(avg_val_loss)

    # Keep the model with the lowest validation loss.
    if avg_val_loss < best_val_loss:
      best_val_loss = avg_val_loss
      best_state = deepcopy(model.state_dict())

    if epoch % 10 == 0:
        print(
            f'Epoch [{epoch}/{num_epochs}], '
            f'Train Loss: {avg_train_loss:.4f}, '
            f'Val Loss: {avg_val_loss:.4f}'
        )

  history = {
      'train_loss': train_losses,
      'val_loss': val_losses
  }

  model.load_state_dict(best_state)
  return model, history


def plot_results(history, user_data, midpoint, predictions, sequence_length, output_dir="."):
    """Plot training results and model predictions"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))

    # Plot training loss
    ax1.plot(history['train_loss'], label='Train')
    ax1.plot(history['val_loss'], label='Validation')
    ax1.set_title('Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE (standardized)')
    ax1.legend()

    # Plot predictions from midpoint
    ax2.plot(range(len(user_data)), user_data['next_heart_rate'], label='Actual')
    ax2.plot(range(midpoint, len(user_data)), predictions, label='Predicted')
    ax2.axvline(x=midpoint, color='r', linestyle='--', label='Prediction Start')
    user_id = user_data['user_id'].iloc[0]
    ax2.set_title(f'Heart Rate Prediction from Midpoint (User {user_id})')
    ax2.set_xlabel('Time Steps')
    ax2.set_ylabel('Heart Rate (bpm)')
    ax2.legend()

    plt.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / 'hr_train_loss_results.png')
    plt.show()
    plt.close(fig)


def get_sequence(row, sequence_length=24):
  # Extract features for each time step
  sequence = []
  for i in range(sequence_length):
      features = [
          row[f'StepTotal_t{i}'],
          row[f'Calories_t{i}'],
          row[f'TotalIntensity_t{i}'],
          row[f'mean_t{i}']
      ]
      sequence.append(features)

  return torch.FloatTensor(sequence)


def evaluate_model(model, test_loader, scaler=None):
    """Evaluate test predictions, restoring bpm when a training scaler is supplied."""
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            outputs, _ = model(batch_X)
            predictions.append(outputs)
            targets.append(batch_y)

    predictions = torch.cat(predictions)
    targets = torch.cat(targets)
    if scaler is not None:
        predictions = predictions * scaler.scale_[-1] + scaler.mean_[-1]
        targets = targets * scaler.scale_[-1] + scaler.mean_[-1]
    mse = nn.MSELoss()(predictions, targets).item()
    rmse = mse ** 0.5
    mae = nn.L1Loss()(predictions, targets).item()
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    return {"mse": mse, "rmse": rmse, "mae": mae,
            "predictions": predictions.numpy().ravel(), "targets": targets.numpy().ravel()}
