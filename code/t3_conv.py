import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from copy import deepcopy
from pathlib import Path

class FitbitDailyDataset(Dataset):
	"""Dataset for daily Fitbit activity data"""
	def __init__(self, features, targets):
		"""
		Args:
			features: numpy array of shape (n_samples, n_features)
			targets: numpy array of activity levels
		"""
		# Reshape features into channels
		self.features = self._organize_channels(features)
		self.targets = torch.LongTensor(np.round(targets.values).astype(np.int64))
		
	def _organize_channels(self, features):
		"""
		Organize features into meaningful channels for CNN
		
		To create a 3D tensor suitable for a CNN input you need  a shape  (n_samples, n_channels, feature_length), where each channel represents a group of related features.

		But the channels have different numbers of features:
		Movement: 5 features
		Activity: 4 features
		Energy (Calories): 1 feature

		So we need to use padding on the smaller ones.
		"""

		# Movement: 5 features
		movement = features[:, 0:5]

		# Activity: 4 features, padded to length 5
		activity = np.pad(
			features[:, 5:9],
			pad_width=((0, 0), (0, 1)),
			mode="constant",
			constant_values=0,
		)

		# Energy: 1 feature, padded to length 5
		energy = np.pad(
			features[:, 9:10],
			pad_width=((0, 0), (0, 4)),
			mode="constant",
			constant_values=0,
		)

		channels = [movement, activity, energy]

		# Stack channels: (n_samples, n_channels, feature_length)
		return torch.FloatTensor(np.stack(channels, axis=1))
		
	def __len__(self):
		return len(self.targets)
		
	def __getitem__(self, idx):
		return self.features[idx], self.targets[idx]

class Conv1DActivityClassifier(nn.Module):
	"""1D CNN for classifying daily activity patterns"""
	def __init__(self, input_channels=3, feature_length=5):  # 5 is max feature length among channels
		super(Conv1DActivityClassifier, self).__init__()

		self.conv1 = nn.Conv1d(input_channels, 32, kernel_size=2, padding=1)
		self.conv2 = nn.Conv1d(32, 64, kernel_size=2, padding=1)
		self.conv3 = nn.Conv1d(64, 128, kernel_size=2, padding=1)

		conv_output_size = self._get_conv_output_size(input_channels, feature_length)

		self.fc1 = nn.Linear(conv_output_size, 64)
		self.dropout = nn.Dropout(0.5)
		self.fc2 = nn.Linear(64, 3)

		
	def _get_conv_output_size(self, channels, length):
		"""
		Calculate the output size of the convolutional layers.
		This method is used to determine the input size for the fully connected layer.
		
		Args:
		channels (int): Number of input channels
		length (int): Length of each channel
		
		Returns:
		int: The total number of elements in the output of the convolutional layers
		"""
		x = torch.randn(1, channels, length)
		x = F.relu(self.conv1(x))
		x = F.max_pool1d(x, 2)
		x = F.relu(self.conv2(x))
		x = F.max_pool1d(x, 2)
		x = F.relu(self.conv3(x))
		x = F.max_pool1d(x, 2)
		return x.numel()
		
	def forward(self, x):
		# Input layer
		x = self.conv1(x)
		x = F.relu(x)
		x = F.max_pool1d(x, 2)

		# First hidden layer
		x = self.conv2(x)
		x = F.relu(x)
		x = F.max_pool1d(x, 2)

		# Second hidden layer
		x = self.conv3(x)
		x = F.relu(x)
		x = F.max_pool1d(x, 2)

		# Classification
		x = torch.flatten(x, start_dim=1)
		x = self.fc1(x)
		x = F.relu(x)
		x = self.dropout(x)
		x = self.fc2(x)

		return F.log_softmax(x, dim=1)
	
def evaluate(model, loader):
	device = next(model.parameters()).device
	criterion = nn.NLLLoss()

	model.eval()
	total_loss = 0.0
	targets_all = []
	predictions_all = []

	with torch.no_grad():
		for features, targets in loader:
			features = features.to(device)
			targets = targets.to(device)

			outputs = model(features)
			loss = criterion(outputs, targets)

			total_loss += loss.item() * len(targets)
			targets_all.extend(targets.cpu().tolist())
			predictions_all.extend(outputs.argmax(dim=1).cpu().tolist())

	report = classification_report(
		targets_all,
		predictions_all,
		labels=[0, 1, 2],
		target_names=["Sedentary", "Moderate", "Very Active"],
		output_dict=True,
		zero_division=0,
	)

	conf_matrix = confusion_matrix(
		targets_all, predictions_all, labels=[0, 1, 2]
	)

	results = {
		"loss": total_loss / len(targets_all),
		"accuracy": report["accuracy"] * 100,
		"f1": report["macro avg"]["f1-score"],
		"report": report,
		"conf_matrix": conf_matrix,
	}

	return results

def train(X, y, num_epochs=20, n_splits=5):
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	folds = StratifiedKFold(
		n_splits=n_splits, shuffle=True, random_state=42
	)

	best_f1 = -1
	best_state = None
	histories = []
	accuracies = []
	f1_scores = []
	conf_matrix = np.zeros((3, 3), dtype=int)

	for fold, (train_idx, val_idx) in enumerate(folds.split(X, y), 1):
		print(f"\n--- Fold {fold}/{n_splits} ---")
		torch.manual_seed(42 + fold)

		train_loader = DataLoader(
			FitbitDailyDataset(X[train_idx], y.iloc[train_idx]),
			batch_size=32,
			shuffle=True,
		)
		val_loader = DataLoader(
			FitbitDailyDataset(X[val_idx], y.iloc[val_idx]),
			batch_size=32,
		)

		model = Conv1DActivityClassifier().to(device)
		optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
		criterion = nn.NLLLoss()

		history = {"train_loss": [], "val_loss": [], "val_acc": []}

		for epoch in range(num_epochs):
			model.train()
			total_loss = 0.0

			for features, targets in train_loader:
				features = features.to(device)
				targets = targets.to(device)

				optimizer.zero_grad()
				loss = criterion(model(features), targets)
				loss.backward()
				optimizer.step()

				total_loss += loss.item() * len(targets)

			train_loss = total_loss / len(train_loader.dataset)
			validation = evaluate(model, val_loader)

			history["train_loss"].append(train_loss)
			history["val_loss"].append(validation["loss"])
			history["val_acc"].append(validation["accuracy"])

			print(
				f"Epoch {epoch + 1}/{num_epochs} | "
				f"Train loss: {train_loss:.4f} | "
				f"Val loss: {validation['loss']:.4f} | "
				f"Val accuracy: {validation['accuracy']:.2f}%"
			)

		histories.append(history)
		accuracies.append(validation["accuracy"])
		f1_scores.append(validation["f1"])
		conf_matrix += validation["conf_matrix"]

		if validation["f1"] > best_f1:
			best_f1 = validation["f1"]
			best_state = deepcopy(model.cpu().state_dict())

	# Average curves across folds
	history = {
		key: np.mean([h[key] for h in histories], axis=0)
		for key in histories[0]
	}

	class_report = (
		f"Accuracy (%): {np.mean(accuracies):.2f} ± {np.std(accuracies):.2f}\n"
		f"F1 macro: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}"
	)

	# Recover the model with the best validation F1
	model = Conv1DActivityClassifier().to(device)
	model.load_state_dict(best_state)

	return model, history, conf_matrix, class_report

def plot_results(history, conf_matrix):
	"""Plot training results and confusion matrix"""
	fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
	
	# Plot training loss
	ax1.plot(history['train_loss'], label='Train')
	ax1.plot(history['val_loss'], label='Validation')
	ax1.set_title('Loss')
	ax1.set_xlabel('Epoch')
	ax1.set_ylabel('Loss')
	ax1.legend()
	
	# Plot accuracy
	ax2.plot(history['val_acc'])
	ax2.set_title('Validation Accuracy')
	ax2.set_xlabel('Epoch')
	ax2.set_ylabel('Accuracy (%)')
	
	# Plot confusion matrix
	sns.heatmap(conf_matrix, annot=True, fmt='d', ax=ax3)
	ax3.set_title('Confusion Matrix')
	ax3.set_xlabel('Predicted')
	ax3.set_ylabel('True')
	
	plt.tight_layout()
	plt.savefig('activity_train_loss_results.png')
	plt.show()

def main():

	random_seed = 42
	torch.manual_seed(random_seed)

	data_path = Path(__file__).resolve().parent.parent / "classification_data.csv"
	
	data_df = pd.read_csv(data_path)

	# Remove nan
	data_df = data_df.dropna()

	# Split into train and test
	X = data_df.drop(columns=["ActivityLevel"]).to_numpy()
	y = data_df["ActivityLevel"]

	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_seed, stratify=y)
	
	model, history, conf_matrix, class_report = train(X_train, y_train)

	print("\nCross-validation results:")
	print(class_report)
	plot_results(history, conf_matrix)

	test_loader = DataLoader(
		FitbitDailyDataset(X_test, y_test), batch_size=32
	)
	results = evaluate(model, test_loader)

	print("\n--- Final test ---")
	print(f"Loss: {results['loss']:.4f}")
	print(pd.DataFrame(results["report"]).T.round(3))
	print("\nConfusion matrix:")
	print(results["conf_matrix"])

	plt.figure(figsize=(6, 5))
	sns.heatmap(
		results["conf_matrix"],
		annot=True,
		fmt="d",
		xticklabels=["Sedentary", "Moderate", "Very Active"],
		yticklabels=["Sedentary", "Moderate", "Very Active"],
	)
	plt.title("Test Confusion Matrix")
	plt.xlabel("Predicted")
	plt.ylabel("True")
	plt.tight_layout()
	plt.savefig("test_confusion_matrix.png")
	plt.show()

if __name__ == "__main__":
	main()