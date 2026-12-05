from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


def prepare_activity_prediction_data(activity_df, k):
    activity_df = activity_df.copy()
    activity_df['ActivityDate'] = pd.to_datetime(activity_df['ActivityDate'])
    # Sort observations by user and date
    activity_df = activity_df.sort_values(['Id', 'ActivityDate'])
    features = [
        'TotalSteps', 'TotalDistance',
        'VeryActiveDistance', 'ModeratelyActiveDistance', 'LightActiveDistance',
        'VeryActiveMinutes', 'FairlyActiveMinutes', 'LightlyActiveMinutes',
        'Calories'
    ]
    target = ['TotalSteps']

    # Group observations by user
    grouped_df = activity_df.groupby('Id')

    previous_day_features = []

    # Create features from the previous k days
    for previous in range(1, k + 1):
        for feature in features:
            column_name = f'{feature}_previous{previous}'
            activity_df[column_name] = grouped_df[feature].shift(previous)
            previous_day_features.append(column_name)

    # Check that previous observations are consecutive days
    for previous in range(1, k + 1):
        previous_date = grouped_df['ActivityDate'].shift(previous)
        valid = (
            activity_df['ActivityDate'] - previous_date
        ) == pd.Timedelta(days=previous)
        activity_df[f'valid_previous{previous}'] = valid

    valid_columns = [f'valid_previous{previous}' for previous in range(1, k + 1)]

    activity_df = activity_df[activity_df[valid_columns].all(axis=1)]

    # Remove rows with missing values
    activity_df = activity_df.dropna(subset=previous_day_features + target)

    # Split features and target
    X = activity_df[previous_day_features].values
    y = activity_df[target].values

    return X, y


class FitbitPredictor(nn.Module):
    def __init__(self, input_size):
        """
        Initialize the FitbitPredictor neural network.

        Args:
            input_size (int): The number of input features.
        """
        super(FitbitPredictor, self).__init__()

        # Define the neural network architecture using a Sequential container
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1)
        )

    def forward(self, x):
        """
        Defines the forward pass of the neural network.

        Args:
            x (torch.Tensor): Input tensor containing the features.

        Returns:
            torch.Tensor: The predicted daily step count.
        """
        # Pass the input through the entire network and return the result
        return self.network(x)


def train_predictor(X_train, y_train, X_val, y_val, epochs=300, batch_size=32, learning_rate=0.001, output_dir="."):
    """Train a daily step predictor on scaled tensors and plot training losses."""
    # Create an instance of the FitbitPredictor model
    # The input size is set to the number of features in the training data
    model = FitbitPredictor(input_size=X_train.shape[1])

    # Define the regression loss
    criterion = nn.MSELoss()

    # Define the optimizer (Adam) with a learning rate of 0.001
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Initialize lists to store training and validation losses
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_state = deepcopy(model.state_dict())

    # Training loop
    for epoch in range(epochs):
        # Set the model to training mode (enables dropout, etc.)
        model.train()
        epoch_train_loss = 0

        # Mini-batch training

        for i in range(0, len(X_train), batch_size):
            # Extract a mini-batch of data
            batch_X = X_train[i:i+batch_size]
            batch_y = y_train[i:i+batch_size]

            # Forward pass: compute the model output for this batch
            outputs = model(batch_X)

            # Compute the loss between the predicted and actual values
            loss = criterion(outputs, batch_y)

            # Backward pass and optimization
            # Clear previous gradients
            # This is necessary because PyTorch accumulates gradients by default.
            # If we don't clear them, the gradients from the previous batch would be
            # added to the current batch's gradients, leading to incorrect updates.
            # By zeroing the gradients, we ensure that each batch starts with a clean slate.
            optimizer.zero_grad()

            loss.backward()        # Compute gradients
            optimizer.step()       # Update model parameters

            epoch_train_loss += loss.item() * batch_X.size(0)

        # Calculate average training loss for the epoch
        avg_train_loss = epoch_train_loss / len(X_train)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        with torch.no_grad():
            val_predictions = model(X_val)
            val_loss = criterion(val_predictions, y_val)
            val_losses.append(val_loss.item())

        # Keep the model with the lowest validation MSE.
        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_state = deepcopy(model.state_dict())

        if epoch % 10 == 0:
            # Print the current epoch and validation loss
            print(f'Epoch [{epoch}/{epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss.item():.4f}')

    # Restore the best validation state before final evaluation.
    model.load_state_dict(best_state)

    # Plot training and validation loss
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / 'loss_plot.png')
    plt.show()
    plt.close()

    # Return the trained model
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate daily step predictions using RMSE and MAE."""
    model.eval()
    with torch.no_grad():
        predictions = model(X_test)
        mse = nn.MSELoss()(predictions, y_test)
        mae = nn.L1Loss()(predictions, y_test)
        rmse = torch.sqrt(mse)

    print(f"RMSE: {rmse.item():.2f} steps")
    print(f"MAE: {mae.item():.2f} steps")
    return rmse.item(), mae.item()
