import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class DataPreprocessor:
   
    def __init__(self, data_path, stock_price_path):
        
        self.data_path = data_path
        self.stock_price_path = stock_price_path
        self.scaler = StandardScaler()
        self.merged_data = None
        
    def load_data(self):
      
        print("Loading datasets...")
        self.data_df = pd.read_csv(self.data_path)
        self.stock_df = pd.read_csv(self.stock_price_path)
        
       
        self.data_df['Date'] = pd.to_datetime(self.data_df['Date'])
        self.stock_df['Date'] = pd.to_datetime(self.stock_df['Date'])
        
        print(f"Data shape: {self.data_df.shape}")
        print(f"Stock Price shape: {self.stock_df.shape}")
        
        return self.data_df, self.stock_df
    
    def check_missing_values(self):
        print("\n=== Missing Values Check ===")
        print("Data dataset:")
        print(self.data_df.isnull().sum())
        print("\nStock Price dataset:")
        print(self.stock_df.isnull().sum())
        
    def merge_datasets(self):
        print("\nMerging datasets on Date...")
        self.merged_data = pd.merge(
            self.data_df, 
            self.stock_df, 
            on='Date', 
            how='inner'
        )
        print(f"Merged data shape: {self.merged_data.shape}")
        return self.merged_data
    
    def create_features(self):
       
        print("\n=== Feature Engineering ===")
        
        # Sort by date to ensure chronological order
        self.merged_data = self.merged_data.sort_values('Date').reset_index(drop=True)
        
        # 1. Previous day's data value
        self.merged_data['prev_day_data'] = self.merged_data['Data'].shift(1)
        
        # 2. Day-over-day change in data
        self.merged_data['data_change'] = self.merged_data['Data'] - self.merged_data['prev_day_data']
        
        # 3. Percentage change in data
        self.merged_data['data_pct_change'] = (
            (self.merged_data['Data'] - self.merged_data['prev_day_data']) / 
            self.merged_data['prev_day_data'] * 100
        )
        
        # 4. Previous day's stock price
        self.merged_data['prev_day_stock'] = self.merged_data['StockPrice'].shift(1)
        
        # 5. Stock price change (for reference/analysis)
        self.merged_data['stock_change'] = (
            self.merged_data['StockPrice'] - self.merged_data['prev_day_stock']
        )
        
        # 6. Stock price percentage change
        self.merged_data['stock_pct_change'] = (
            (self.merged_data['StockPrice'] - self.merged_data['prev_day_stock']) / 
            self.merged_data['prev_day_stock'] * 100
        )
        
        # 7. Ratio of current data to previous day's data
        self.merged_data['data_ratio'] = (
            self.merged_data['Data'] / self.merged_data['prev_day_data']
        )
        
        # 8. Moving averages of data (3-day and 7-day)
        self.merged_data['data_ma3'] = self.merged_data['Data'].rolling(window=3).mean()
        self.merged_data['data_ma7'] = self.merged_data['Data'].rolling(window=7).mean()
        
        # 9. Deviation from moving average
        self.merged_data['data_dev_from_ma3'] = (
            self.merged_data['Data'] - self.merged_data['data_ma3']
        )
        
        self.merged_data = self.merged_data.dropna().reset_index(drop=True)
        
        print(f"Features created. Dataset shape after feature engineering: {self.merged_data.shape}")
        print("\nFeature columns:")
        print(self.merged_data.columns.tolist())
        
        return self.merged_data
    
    def prepare_train_test_data(self, test_size=0.2):
      
        print(f"\n=== Preparing Train/Test Split (test_size={test_size}) ===")
        
        # Features to use for prediction
        feature_columns = [
            'prev_day_data',
            'data_change',
            'data_pct_change',
            'prev_day_stock',
            'data_ratio',
            'data_ma3',
            'data_ma7',
            'data_dev_from_ma3'
        ]
        
        target = 'StockPrice'
        
        X = self.merged_data[feature_columns]
        y = self.merged_data[target]
        
        split_idx = int(len(X) * (1 - test_size))
        
        X_train = X[:split_idx]
        X_test = X[split_idx:]
        y_train = y[:split_idx]
        y_test = y[split_idx:]
        
        print(f"Training set size: {len(X_train)}")
        print(f"Testing set size: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test):
      
        print("\n=== Scaling Features ===")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        X_train_scaled = pd.DataFrame(
            X_train_scaled, 
            columns=X_train.columns,
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            X_test_scaled, 
            columns=X_test.columns,
            index=X_test.index
        )
        
        print("Features scaled successfully.")
        
        return X_train_scaled, X_test_scaled
    
    def get_full_dataset(self):
        return self.merged_data

if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor(
        data_path='../data/Data.csv',
        stock_price_path='../data/StockPrice.csv'
    )
    
    # Load data
    data_df, stock_df = preprocessor.load_data()
    
    # Check missing values
    preprocessor.check_missing_values()
    
    # Merge datasets
    merged = preprocessor.merge_datasets()
    
    # Create features
    processed_data = preprocessor.create_features()
    
    # Prepare train/test data
    X_train, X_test, y_train, y_test = preprocessor.prepare_train_test_data()
    
    # Scale features
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    print("\n=== Data Preprocessing Complete ===")
    print(f"Final dataset shape: {processed_data.shape}")
