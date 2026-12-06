import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

class FitbitDataPreprocessor:
    def __init__(self):
        self.scalers = {}
        
    def load_daily_activity(self, path):
        """Load and preprocess daily activity data"""
        daily = pd.read_csv(f"{path}/full_dailyActivity_merged.csv")
        daily['ActivityDate'] = pd.to_datetime(daily['ActivityDate'])
        return daily
    
    def load_heart_rate(self, path):
        """Load and preprocess heart rate data"""
        heart = pd.read_csv(f"{path}/full_heartrate_seconds_merged.csv")
        heart['Time'] = pd.to_datetime(heart['Time'], format='%m/%d/%Y %I:%M:%S %p')
        # Resample to hourly averages to reduce data size
        heart = heart.groupby(['Id', pd.Grouper(key='Time', freq='h')])['Value'].agg(['mean', 'std']).reset_index()
        return heart
    
    def load_sleep_data(self, path):
        """Load and preprocess sleep data"""
        sleep = pd.read_csv(f"{path}/full_sleepDay_merged.csv")
        sleep['SleepDay'] = pd.to_datetime(sleep['SleepDay'])
        return sleep
    
    def create_daily_features(self, daily_df):
        """Create features from daily activity data"""
        # Calculate activity ratios
        daily_df['ActiveToSedentaryRatio'] = (daily_df['VeryActiveMinutes'] + 
                                             daily_df['FairlyActiveMinutes'] + 
                                             daily_df['LightlyActiveMinutes']) / daily_df['SedentaryMinutes']
        
        # Calculate distance ratios
        daily_df['ActiveDistance'] = (daily_df['VeryActiveDistance'] + 
                                    daily_df['ModeratelyActiveDistance'] + 
                                    daily_df['LightActiveDistance'])
        
        # Calculate steps per minute of activity
        active_minutes = (daily_df['VeryActiveMinutes'] + 
                         daily_df['FairlyActiveMinutes'] + 
                         daily_df['LightlyActiveMinutes'])
        daily_df['StepsPerActiveMinute'] = daily_df['TotalSteps'] / active_minutes.replace(0, 1)
        
        return daily_df
    
    def create_time_features(self, df, date_column):
        """Create temporal features"""
        df['DayOfWeek'] = df[date_column].dt.dayofweek
        df['Weekend'] = df[date_column].dt.dayofweek.isin([5, 6]).astype(int)
        df['Month'] = df[date_column].dt.month
        return df
    
    def merge_hourly_data(self, path):
        """Merge hourly activity, calories, and steps"""
        hourly_steps = pd.read_csv(f"{path}/full_hourlySteps_merged.csv")
        hourly_calories = pd.read_csv(f"{path}/full_hourlyCalories_merged.csv")
        hourly_intensities = pd.read_csv(f"{path}/full_hourlyIntensities_merged.csv")
        
        # Convert time columns
        for df in [hourly_steps, hourly_calories, hourly_intensities]:
            df['ActivityHour'] = pd.to_datetime(df['ActivityHour'], format='%m/%d/%Y %I:%M:%S %p')
        
        # Merge all hourly data
        hourly = pd.merge(hourly_steps, hourly_calories, on=['Id', 'ActivityHour'])
        hourly = pd.merge(hourly, hourly_intensities, on=['Id', 'ActivityHour'])
        
        return hourly
    
    def prepare_sequence_data(self, hourly_df, heart_df, sequence_length=24):
        """Prepare sequence data for time series analysis"""
        # Merge hourly activity with heart rate data
        merged = pd.merge(hourly_df, heart_df, 
                         left_on=['Id', 'ActivityHour'],
                         right_on=['Id', 'Time'],
                         how='left')
        
        # Sort by Id and time
        merged = merged.sort_values(['Id', 'ActivityHour'])
        
        # Create sequences
        sequences = []
        targets = []
        
        for user_id in merged['Id'].unique():
            user_data = merged[merged['Id'] == user_id]
            
            for i in range(len(user_data) - sequence_length):
                sequence = user_data.iloc[i:i+sequence_length]
                target = user_data.iloc[i+sequence_length]
                
                # Only keep sequences with no missing data
                if not sequence.isnull().any().any():
                    sequences.append(sequence)
                    targets.append(target)
        
        return sequences, targets
    
    def prepare_classification_data(self, daily_df):
        """Prepare data for activity classification"""
        # Create activity level labels
        daily_df['ActivityLevel'] = pd.cut(daily_df['TotalSteps'],
                                         bins=[0, 5000, 10000, float('inf')],
                                         include_lowest=True,
                                         labels=[0, 1, 2])  # Sedentary, Moderate, Very Active
        
        features = ['TotalSteps', 'TotalDistance', 'VeryActiveDistance',
                   'ModeratelyActiveDistance', 'LightActiveDistance',
                   'VeryActiveMinutes', 'FairlyActiveMinutes', 'LightlyActiveMinutes',
                   'SedentaryMinutes', 'Calories']
        
        X = daily_df[features]
        y = daily_df['ActivityLevel']
        
        # Keep raw features; scaling is fitted within each training fold.
        classification_df = X.copy()
        classification_df['ActivityLevel'] = y

        return X.to_numpy(), y, classification_df

    def prepare_heart_rate_prediction_data(self, merged_hourly, sequence_length=24):
        """Build consecutive hourly windows without fitting any scalers."""
        features = ['StepTotal', 'Calories', 'TotalIntensity', 'mean']
        merged_hourly = merged_hourly.copy()
        merged_hourly['ActivityHour'] = pd.to_datetime(merged_hourly['ActivityHour'])
        merged_hourly = merged_hourly.sort_values(['Id', 'ActivityHour'])
        X, y, data = [], [], []

        for user_id, user_rows in merged_hourly.groupby('Id'):
            values = user_rows[features].to_numpy()
            times = user_rows['ActivityHour'].reset_index(drop=True)
            for i in range(len(values) - sequence_length):
                window_times = times.iloc[i:i + sequence_length + 1]
                if not window_times.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
                    continue
                if not np.isfinite(values[i:i + sequence_length + 1]).all():
                    continue
                sequence = values[i:i + sequence_length]
                next_hr = values[i + sequence_length, -1]
                X.append(sequence)
                y.append(next_hr)
                row = {
                    f'{feat}_t{t}': sequence[t, j]
                    for t in range(sequence_length) for j, feat in enumerate(features)
                }
                row['next_heart_rate'] = next_hr
                row['user_id'] = user_id
                row['target_time'] = times.iloc[i + sequence_length]
                data.append(row)

        return np.array(X), np.array(y), pd.DataFrame(data)

    def prepare_lstm_data(self, merged_hourly, sequence_length=24):
        """Split each user's hours 70/15/15 before building and scaling windows."""
        features = ['StepTotal', 'Calories', 'TotalIntensity', 'mean']
        hourly = merged_hourly.copy()
        hourly['ActivityHour'] = pd.to_datetime(hourly['ActivityHour'])
        hourly = hourly.sort_values(['Id', 'ActivityHour'])
        hourly = hourly.drop_duplicates(['Id', 'ActivityHour'])
        parts = [[], [], []]
        for _, user_data in hourly.groupby('Id'):
            train_end = int(len(user_data) * 0.7)
            val_end = int(len(user_data) * 0.85)
            for destination, chunk in zip(parts, [
                user_data.iloc[:train_end],
                user_data.iloc[train_end:val_end],
                user_data.iloc[val_end:],
            ]):
                destination.append(chunk)

        train_hours, val_hours, test_hours = [pd.concat(part) for part in parts]
        scaler = StandardScaler()
        scaler.fit(train_hours[features].replace([np.inf, -np.inf], np.nan).dropna())
        self.scalers['heart_rate'] = scaler

        datasets = []
        for hours in [train_hours, val_hours, test_hours]:
            _, _, frame = self.prepare_heart_rate_prediction_data(hours, sequence_length)
            if frame.empty:
                raise ValueError('No consecutive windows in a partition. Check sequence length and coverage.')
            for t in range(sequence_length):
                columns = [f'{feat}_t{t}' for feat in features]
                frame[columns] = (
                    frame[columns].to_numpy() - scaler.mean_
                ) / scaler.scale_
            frame['next_heart_rate'] = (
                frame['next_heart_rate'] - scaler.mean_[-1]
            ) / scaler.scale_[-1]
            datasets.append(frame.reset_index(drop=True))

        return *datasets, scaler

    def process_all_data(self, data_path):
        """Process all data and prepare for both tasks"""
        # Load all data
        daily_df = self.load_daily_activity(data_path)
        heart_df = self.load_heart_rate(data_path)
        hourly_df = self.merge_hourly_data(data_path)
        sleep_df = self.load_sleep_data(data_path)
        
        # Create features
        daily_df = self.create_daily_features(daily_df)
        daily_df = self.create_time_features(daily_df, 'ActivityDate')
        
        # Prepare data for both tasks
        X_class, y_class, classification_df = self.prepare_classification_data(daily_df)
        X_hr, y_hr, hr_df = self.prepare_heart_rate_prediction_data(
            pd.merge(hourly_df, heart_df, 
                    left_on=['Id', 'ActivityHour'],
                    right_on=['Id', 'Time'],
                    how='inner')
        )
        
        return {
            'classification': (X_class, y_class, classification_df),
            'heart_rate': (X_hr, y_hr, hr_df),
            'daily_df': daily_df,
            'hourly_df': hourly_df,
            'heart_df': heart_df,
            'sleep_df': sleep_df
        }

def visualize_class_ds(classification_df):
    plt.figure(figsize=(12, 6))
    sns.countplot(x='ActivityLevel', data=classification_df)
    plt.title('Distribution of Activity Levels')
    plt.savefig('activity_level_distribution.png')
    plt.close()

    # Correlation heatmap for classification features
    plt.figure(figsize=(12, 10))
    sns.heatmap(classification_df.corr(), annot=True, cmap='coolwarm', linewidths=0.5)
    plt.title('Correlation Heatmap of Classification Features')
    plt.savefig('classification_correlation_heatmap.png')
    plt.close()

def visualize_hr_ds(hr_df):
    # Visualize heart rate prediction data
    plt.figure(figsize=(12, 6))
    sns.histplot(data=hr_df, x='next_heart_rate', kde=True)
    plt.title('Distribution of Next Hour Heart Rate')
    plt.savefig('heart_rate_distribution.png')
    plt.close()

    # Time series plot of heart rate for a random user
    random_user = hr_df['user_id'].sample(1).iloc[0]
    user_data = hr_df[hr_df['user_id'] == random_user]
    plt.figure(figsize=(15, 6))
    plt.plot(range(len(user_data)), user_data['next_heart_rate'])
    plt.title(f'Heart Rate Time Series for User {random_user}')
    plt.xlabel('Time Steps')
    plt.ylabel('Heart Rate')
    plt.savefig('heart_rate_time_series.png')
    plt.close()

def visualize_stat_ds(daily_df):
    # Visualize daily activity statistics
    plt.figure(figsize=(15, 5))
    daily_df[['TotalSteps', 'Calories', 'ActiveToSedentaryRatio']].boxplot()
    plt.title('Daily Activity Statistics')
    plt.savefig('daily_activity_boxplot.png')
    plt.close()


def main():
    preprocessor = FitbitDataPreprocessor()
    data_path = Path(__file__).resolve().parent.parent / "data" / "full_path_clean"
    
    # Process all data
    data_dict = preprocessor.process_all_data(data_path)
    with open("data_dict.pkl", "wb") as fp:
      pickle.dump(data_dict, fp)
    
    # For activity classification
    X_class, y_class, classification_df = data_dict['classification']
    print("Classification data shape:", X_class.shape)
    print("Activity level distribution:")
    print(pd.Series(y_class).value_counts())
    
    # Save the combined DataFrame to a CSV file
    classification_df.to_csv("classification_data.csv", index=False)
    print("\nClassification data saved to 'classification_data.csv'")

    visualize_class_ds(classification_df)
    # For heart rate prediction
    X_hr, y_hr, hr_df = data_dict['heart_rate']
    print("\nHeart rate prediction data shape:", X_hr.shape)
    
    # Save the combined DataFrame to a CSV file
    hr_df.to_csv("hr_data.csv", index=False)
    print("\nHR data saved to 'hr_data.csv'")

    visualize_hr_ds(hr_df)
    # Basic statistics
    daily_df = data_dict['daily_df']
    print("\nDaily activity statistics:")
    print(daily_df[['TotalSteps', 'Calories', 'ActiveToSedentaryRatio']].describe())

    visualize_stat_ds(daily_df)
if __name__ == "__main__":
    main()
