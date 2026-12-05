from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


def prepare_sleep_prediction_data(activity_df, sleep_df):
    """
    Prepare features and target for sleep prediction
    activity of day D -> minutes asleep in the night after D (the sleep that ends on D + 1)
    """
    activity_df = activity_df.copy()
    sleep_df = sleep_df.copy()

    # Dates as real dates (in the cleaned CSVs they are text such as '2016-04-12')
    activity_df['ActivityDate'] = pd.to_datetime(activity_df['ActivityDate'])
    sleep_df['SleepDay'] = pd.to_datetime(sleep_df['SleepDay'])

    # SleepDay is the date on which the sleep ENDS, so the night after day D has SleepDay = D + 1
    activity_df['NextSleepDay'] = activity_df['ActivityDate'] + pd.to_timedelta(1, unit='D')

    # Merge activity and sleep data
    df = activity_df.merge(sleep_df, left_on=['Id', 'NextSleepDay'], right_on=['Id', 'SleepDay'], how='inner')

    # Select features to use
    features = [
        'TotalSteps', 'TotalDistance',
        'VeryActiveDistance', 'ModeratelyActiveDistance', 'LightActiveDistance',
        'VeryActiveMinutes', 'FairlyActiveMinutes', 'LightlyActiveMinutes'
    ]

    # Select target to predict
    target = ['TotalMinutesAsleep']

    # Split features and target
    X = df[features].values
    y = df[target].values

    return X, y

def predict_sleep(model, scaler, features):
    """
    Make predictions using the trained model
    """
    # Scale features
    scaled_features = scaler.transform(features)

    # Convert to tensor and predict
    model.eval()
    with torch.no_grad():
        inputs = torch.tensor(scaled_features, dtype=torch.float32)
        prediction = model(inputs).numpy()
        return prediction

class FitbitSleepPredictor(nn.Module):
    def __init__(self, input_size):
        """
        Initialize the FitbitSleepPredictor neural network.

        Args:
            input_size (int): The number of input features.
        """
        super(FitbitSleepPredictor, self).__init__()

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
            torch.Tensor: The predicted sleep duration.
        """
        # Pass the input through the entire network and return the result
        return self.network(x)


def train_sleep_predictor(X, y, epochs=300, batch_size=32, learning_rate=0.001,
                          random_state=42, output_dir="."):
    """
    Train a neural network model to predict sleep duration based on Fitbit activity data.

    Args:
        X (numpy.ndarray): Input features (activity data)
        y (numpy.ndarray): Target values (sleep duration)
        epochs (int): Number of training epochs
        batch_size (int): Size of mini-batches for training
        random_state (int): Random seed for the data splits.
        output_dir (str or Path): Directory for the training loss plot.

    Returns:
        tuple: Trained model, feature scaler, scaled test inputs and test targets.
    """
    # Use 70% for training and reserve 30% for validation and testing.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=random_state
    )
    # Split the remaining data equally: 15% validation and 15% test.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=random_state
    )

    # Initialize the feature scaler
    scaler = StandardScaler()

    # Fit the scaler to the training data and transform it
    X_train = scaler.fit_transform(X_train)
    
    # Transform validation and test data using the training scaler
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Convert numpy arrays to PyTorch tensors for use with PyTorch models
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    y_val = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)
    y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)
    
    
    # Create an instance of the FitbitSleepPredictor model
    # The input size is set to the number of features in the training data
    model = FitbitSleepPredictor(input_size=X_train.shape[1])
    
    # Define the loss function (Mean Squared Error for regression tasks)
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

    # Keep test data for final evaluation outside training.
    return model, scaler, X_test, y_test

def evaluate_model(model, X_test, y_test):
    model.eval()

    with torch.no_grad():
        predictions = model(X_test)
        mse = nn.MSELoss()(predictions, y_test)
        mae = nn.L1Loss()(predictions, y_test)
        rmse = torch.sqrt(mse)

    print(f"RMSE: {rmse.item():.2f} minutes")
    print(f"MAE: {mae.item():.2f} minutes")

    return rmse.item(), mae.item()
