import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os


class StockPricePredictor:
   
    def __init__(self):
        """Initialize the predictor with multiple models."""
        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=1.0),
            'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
            'Random Forest': RandomForestRegressor(
                n_estimators=100, 
                random_state=42,
                max_depth=10,
                min_samples_split=5
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100,
                random_state=42,
                max_depth=5,
                learning_rate=0.1
            ),
            'K-Nearest Neighbors': KNeighborsRegressor(n_neighbors=5),
            'Support Vector Machine': SVR(kernel='rbf', C=100, gamma=0.1)
        }
        
        self.trained_models = {}
        self.results = {}
        
    def train_all_models(self, X_train, y_train):
       
        print("\n" + "="*60)
        print("TRAINING ALL MODELS")
        print("="*60)
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            print(f"✓ {name} trained successfully")
        
        print("\n" + "="*60)
        print("ALL MODELS TRAINED")
        print("="*60)
    
    def evaluate_model(self, model, X_train, y_train, X_test, y_test, model_name):
       
        # Training predictions
        y_train_pred = model.predict(X_train)
        train_mse = mean_squared_error(y_train, y_train_pred)
        train_rmse = np.sqrt(train_mse)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        train_r2 = r2_score(y_train, y_train_pred)
        
        # Testing predictions
        y_test_pred = model.predict(X_test)
        test_mse = mean_squared_error(y_test, y_test_pred)
        test_rmse = np.sqrt(test_mse)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        test_mape = np.mean(np.abs((y_test - y_test_pred) / y_test)) * 100
        
        results = {
            'model_name': model_name,
            'train_mse': train_mse,
            'train_rmse': train_rmse,
            'train_mae': train_mae,
            'train_r2': train_r2,
            'test_mse': test_mse,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'test_r2': test_r2,
            'test_mape': test_mape,
            'y_train_pred': y_train_pred,
            'y_test_pred': y_test_pred
        }
        
        return results
    
    def evaluate_all_models(self, X_train, y_train, X_test, y_test):
        
        print("\n" + "="*60)
        print("EVALUATING ALL MODELS")
        print("="*60)
        
        results_list = []
        
        for name, model in self.trained_models.items():
            print(f"\nEvaluating {name}...")
            results = self.evaluate_model(model, X_train, y_train, X_test, y_test, name)
            self.results[name] = results
            
            # Add to results list (without predictions for cleaner DataFrame)
            results_summary = {k: v for k, v in results.items() 
                             if k not in ['y_train_pred', 'y_test_pred']}
            results_list.append(results_summary)
            
            print(f"✓ {name} evaluated")
            print(f"  Test R² Score: {results['test_r2']:.4f}")
            print(f"  Test RMSE: {results['test_rmse']:.4f}")
        
        # Create results DataFrame
        results_df = pd.DataFrame(results_list)
        results_df = results_df.sort_values('test_r2', ascending=False)
        
        print("\n" + "="*60)
        print("EVALUATION COMPLETE")
        print("="*60)
        
        return results_df
    
    def print_results_summary(self, results_df):
        
        print("\n" + "="*60)
        print("MODEL PERFORMANCE SUMMARY")
        print("="*60)
        print("\nRanked by Test R² Score (Higher is Better):\n")
        
        for idx, row in results_df.iterrows():
            print(f"{row['model_name']}")
            print(f"  {'─' * 50}")
            print(f"  Training Metrics:")
            print(f"    • R² Score: {row['train_r2']:.4f}")
            print(f"    • RMSE:     {row['train_rmse']:.4f}")
            print(f"    • MAE:      {row['train_mae']:.4f}")
            print(f"  Testing Metrics:")
            print(f"    • R² Score: {row['test_r2']:.4f}")
            print(f"    • RMSE:     {row['test_rmse']:.4f}")
            print(f"    • MAE:      {row['test_mae']:.4f}")
            print(f"    • MAPE:     {row['test_mape']:.2f}%")
            print()
        
        # Identify best model
        best_model = results_df.iloc[0]
        print("="*60)
        print(f"🏆 BEST MODEL: {best_model['model_name']}")
        print(f"   Test R² Score: {best_model['test_r2']:.4f}")
        print(f"   Test RMSE: {best_model['test_rmse']:.4f}")
        print("="*60)
    
    def get_best_model(self, results_df):
       
        best_model_name = results_df.iloc[0]['model_name']
        best_model = self.trained_models[best_model_name]
        best_results = self.results[best_model_name]
        
        return best_model_name, best_model, best_results
    
    def save_model(self, model, model_name, save_dir='../models'):
        
        os.makedirs(save_dir, exist_ok=True)
        filename = os.path.join(save_dir, f"{model_name.replace(' ', '_').lower()}.pkl")
        joblib.dump(model, filename)
        print(f"Model saved to {filename}")
    
    def load_model(self, model_path):
        
        model = joblib.load(model_path)
        print(f"Model loaded from {model_path}")
        return model
    
    def predict(self, model, X):
        
        return model.predict(X)
    
    def get_feature_importance(self, model_name):
       
        if model_name not in self.trained_models:
            print(f"Model {model_name} not found.")
            return None
        
        model = self.trained_models[model_name]
        
        # Check if model has feature_importances_ attribute
        if hasattr(model, 'feature_importances_'):
            return model.feature_importances_
        else:
            print(f"{model_name} does not support feature importance.")
            return None


if __name__ == "__main__":
    print("Stock Price Predictor Module")
    print("This module should be imported and used with preprocessed data.")
