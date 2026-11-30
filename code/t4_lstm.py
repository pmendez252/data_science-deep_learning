import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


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
        
        # LSTM layer
        # input_size: number of features in input
        # hidden_size: number of features in hidden state
        # num_layers: number of recurrent layers
        # batch_first: input and output tensors are provided as (batch, seq, feature)
        # dropout: introduces a Dropout layer on the outputs of each LSTM layer except the last layer

    def forward(self, x, hidden=None):
        # Input shape: (batch, seq_len, features)
        
        # LSTM layers
        # lstm_out shape: (batch, seq_len, hidden_size)
        # hidden shape: (num_layers, batch, hidden_size)
        # cell shape: (num_layers, batch, hidden_size)
        
        
        return out



def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, num_epochs=10, device='cuda'):
    """Generic training function"""
    #TODO

    return model, history

def plot_results(history, user_data, midpoint, predictions, sequence_length):
    """Plot training results and model predictions"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))
  
    # Plot training loss
    ax1.plot(history['train_loss'], label='Train')
    ax1.plot(history['test_loss'], label='Test')
    ax1.set_title('Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
        
    # Plot predictions from midpoint
    ax2.plot(range(len(user_data)), user_data['next_heart_rate'], label='Actual')
    ax2.plot(range(midpoint, len(user_data)), predictions, label='Predicted')
    ax2.axvline(x=midpoint, color='r', linestyle='--', label='Prediction Start')
    ax2.set_title(f'Heart Rate Prediction from Midpoint (User {random_user})')
    ax2.set_xlabel('Time Steps')
    ax2.set_ylabel('Heart Rate')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('hr_train_loss_results.png')
    plt.show()

def get_sequence(row):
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
  
  #print(sequence)
  return torch.FloatTensor(sequence)


if __name__  == "__main__":
  data = pd.read_csv("hr_data.csv")    

  # Split data into train and test sets

  # Create datasets and loaders

  # Create model, loss criterion and optimizer

  # Initialize and train model
  

  ############ VALIDATION
  # Select a random user

  # Predict from a certain point of the sequence

  plot_results(history, user_data, midpoint, predictions, sequence_length)


