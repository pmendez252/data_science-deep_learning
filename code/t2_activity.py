from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score


class ActivityDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class ActivityClassifier(nn.Module):
    def __init__(self, input_size=3, num_classes=3):
        super(ActivityClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes)
        )
    
    def forward(self, x):
        return self.network(x)

def prepare_data(df, random_state=42):
    # Extract relevant features from the DataFrame
    # We're using 'TotalSteps', 'TotalDistance', and 'VeryActiveMinutes' as our input features
    X = df[['TotalSteps', 'TotalDistance', 'VeryActiveMinutes']].values
    
    # Create labels based on activity intensity
    # We'll categorize each day's activity into one of three levels:
    # 'very active', 'moderately active', or 'lightly active'
    conditions = [
        # Condition for 'very active':
        # VeryActiveMinutes is greater than 30 or TotalSteps is greater than 10000
        (df['VeryActiveMinutes'] > 30) | (df['TotalSteps'] > 10000),
        
        # Condition for 'moderately active':
        # FairlyActiveMinutes is greater than 20 or TotalSteps is between 7500 and 10000
        (df['FairlyActiveMinutes'] > 20) | ((df['TotalSteps'] > 7500) & (df['TotalSteps'] <= 10000)),
        
        # If neither of the above conditions are met, it's considered 'lightly active'
        True  # This condition will always be true, catching all remaining cases
    ]
    
    # Define the choices corresponding to each condition
    choices = ['very active', 'moderately active', 'lightly active']
    
    # Use numpy.select to create labels based on the conditions
    # If none of the conditions are met (which shouldn't happen due to the 'True' condition),
    # the default value 'lightly active' will be used
    y = np.select(conditions, choices, default='lightly active')
    
    # Encode the string labels into numerical values
    # This is necessary because most machine learning models require numerical inputs
    le = LabelEncoder()
    y = le.fit_transform(y)
    
    return split_data(X, y, random_state=random_state), le


def split_data(X, y, random_state=42):
    """Split unscaled data into stratified training, validation and test sets."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=random_state, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def prepare_multitable_classification_data(activity_df, mets_df, random_state=42):
    """Combine daily activity and METs and prepare four activity classes."""
    activity_df = activity_df.copy()
    mets_df = mets_df.copy()

    mets_df['ActivityMinute'] = pd.to_datetime(
        mets_df['ActivityMinute'], format='%m/%d/%Y %I:%M:%S %p'
    )

    mets_df['ActivityDate'] = (
        mets_df['ActivityMinute'].dt.normalize()
    )

    activity_df['ActivityDate'] = pd.to_datetime(
        activity_df['ActivityDate']
    ).dt.normalize()

    mets_df['METs'] = mets_df['METs'] / 10

    daily_mets_df = mets_df.groupby(
        ['Id', 'ActivityDate']
        ).agg(
            MeanMETs=('METs', 'mean'),
            MaxMETs=('METs', 'max'),
            StdMETs=('METs', 'std'),
        ).reset_index()

    merged_df = pd.merge(
        activity_df,
        daily_mets_df,
        on=['Id', 'ActivityDate'],
        how='inner'
    )
    very_active = (
        (merged_df['VeryActiveMinutes'] > 30) | (merged_df['TotalSteps'] > 10000)
    )
    moderately_active = (
        (merged_df['FairlyActiveMinutes'] > 20)
        | ((merged_df['TotalSteps'] > 7500) & (merged_df['TotalSteps'] <= 10000))
    )
    sedentary = (
            (merged_df['LightlyActiveMinutes'] < 240)
            & (merged_df['FairlyActiveMinutes'] == 0)
            & (merged_df['VeryActiveMinutes'] == 0)
    )

    y_names = np.select(
            [very_active, moderately_active, sedentary],
            ['very active', 'moderately active', 'sedentary'],
            default='lightly active',
    )

    le = LabelEncoder()
    le.fit(['very active', 'moderately active', 'lightly active', 'sedentary'])
    y = le.transform(y_names)

    X = merged_df[
            [
                    'TotalSteps', 'Calories', 'MeanMETs', 'MaxMETs', 'StdMETs',
                    'LightlyActiveMinutes', 'FairlyActiveMinutes', 'VeryActiveMinutes',
            ]
    ].to_numpy()

    return split_data(X, y, random_state=random_state), le


def visualize_data(X, y, label_encoder, t=2, output_dir="."):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = ['red', 'green', 'blue', 'orange']
    very_active_col = 7 if t == 3 else 2

    X_scaled = StandardScaler().fit_transform(X)
    X_pca = PCA(n_components=2).fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(10, 8))
    fig_pca, ax_pca = plt.subplots(figsize=(10, 8))

    for class_id, class_name in enumerate(label_encoder.classes_):
        mask = y == class_id
        color = colors[class_id]

        ax.scatter(
                X[mask, 0], X[mask, very_active_col],
                color=color, label=class_name, alpha=0.6,
        )
        ax_pca.scatter(
                X_pca[mask, 0], X_pca[mask, 1],
                color=color, label=class_name, alpha=0.6,
        )

    ax.set_xlabel('Total Steps')
    ax.set_ylabel('Very Active Minutes')
    ax.set_title('Activity Classification Visualization')
    ax.legend()

    ax_pca.set_xlabel('First Principal Component')
    ax_pca.set_ylabel('Second Principal Component')
    ax_pca.set_title('Activity Classification Visualization (PCA)')
    ax_pca.legend()

    fig.savefig(output_dir / f'activity_visualization-task{t}.png', bbox_inches='tight')
    fig_pca.savefig(output_dir / f'activity_visualization_pca-task{t}.png', bbox_inches='tight')

    plt.show()


def train_model(train_loader, val_loader, epochs=100, learning_rate=0.001,
                input_size=3, num_classes=3, t=2, output_dir="."):
    model = ActivityClassifier(input_size=input_size, num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_state = deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        epoch_train_loss = 0

        for batch_X, batch_y in train_loader:
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item() * batch_X.size(0)

        avg_train_loss = epoch_train_loss / len(train_loader.dataset)
        train_losses.append(avg_train_loss)

        model.eval()
        epoch_val_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                val_predictions = model(batch_X)
                val_loss = criterion(val_predictions, batch_y)
                epoch_val_loss += val_loss.item() * batch_X.size(0)

        avg_val_loss = epoch_val_loss / len(val_loader.dataset)
        val_losses.append(avg_val_loss)

        # Keep the model with the lowest validation cross entropy.
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = deepcopy(model.state_dict())

        if epoch % 10 == 0:
            print(
                f'Epoch [{epoch}/{epochs}], '
                f'Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}'
            )

    # Restore the best validation state before final evaluation.
    model.load_state_dict(best_state)

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f'loss_plot-task{t}.png')
    plt.show()
    plt.close()

    return model


def predict_activity(model, features, scaler, label_encoder):
    model.eval()
    scaled_features = scaler.transform(features)
    with torch.no_grad():
        inputs = torch.FloatTensor(scaled_features)
        outputs = model(inputs)
        _, predicted = outputs.max(1)
        return label_encoder.inverse_transform(predicted.numpy())


def evaluate_model(model, X_test, y_test):
    """Evaluate classification on scaled test tensors."""
    model.eval()
    with torch.no_grad():
        predictions = model(X_test)
        predicted_classes = predictions.argmax(dim=1)
        y_true = y_test.numpy()
        y_pred = predicted_classes.numpy()

    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(
        y_true, y_pred, labels=np.arange(predictions.shape[1]),
        average='macro', zero_division=0
    )
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"F1-Score: {f1:.4f}")
    return accuracy, f1
