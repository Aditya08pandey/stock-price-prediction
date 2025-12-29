import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os


class Visualizer:
    
    def __init__(self, output_dir='../results/plots'):
       
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
        plt.rcParams['font.size'] = 10
    
    def plot_data_overview(self, data_df, stock_df, save=True):
       
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        
        # Plot Data values
        axes[0].plot(data_df['Date'], data_df['Data'], 
                    color='blue', linewidth=2, marker='o', markersize=3)
        axes[0].set_title('Data Values Over Time', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Date')
        axes[0].set_ylabel('Data Value')
        axes[0].grid(True, alpha=0.3)
        
        # Plot Stock Prices
        axes[1].plot(stock_df['Date'], stock_df['StockPrice'], 
                    color='green', linewidth=2, marker='o', markersize=3)
        axes[1].set_title('Stock Prices Over Time', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Date')
        axes[1].set_ylabel('Stock Price ($)')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, 'data_overview.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {filepath}")
        
        plt.show()
    
    def plot_correlation_analysis(self, merged_data, save=True):
       
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Scatter plot: Data change vs Stock price change
        axes[0].scatter(merged_data['data_change'], merged_data['stock_change'], 
                       alpha=0.6, color='purple', s=50)
        axes[0].set_title('Data Change vs Stock Price Change', 
                         fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Data Change (Previous Day)')
        axes[0].set_ylabel('Stock Price Change ($)')
        axes[0].grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(merged_data['data_change'], merged_data['stock_change'], 1)
        p = np.poly1d(z)
        axes[0].plot(merged_data['data_change'], 
                    p(merged_data['data_change']), 
                    "r--", linewidth=2, label='Trend Line')
        axes[0].legend()
        
        # Correlation heatmap
        corr_cols = ['Data', 'data_change', 'data_pct_change', 
                     'StockPrice', 'stock_change', 'stock_pct_change']
        corr_matrix = merged_data[corr_cols].corr()
        
        sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', 
                   center=0, ax=axes[1], cbar_kws={'label': 'Correlation'})
        axes[1].set_title('Correlation Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, 'correlation_analysis.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {filepath}")
        
        plt.show()
    
    def plot_feature_distributions(self, merged_data, save=True):
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Data change distribution
        axes[0, 0].hist(merged_data['data_change'], bins=30, 
                       color='blue', alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Distribution of Data Changes', fontweight='bold')
        axes[0, 0].set_xlabel('Data Change')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Stock price change distribution
        axes[0, 1].hist(merged_data['stock_change'], bins=30, 
                       color='green', alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Distribution of Stock Price Changes', fontweight='bold')
        axes[0, 1].set_xlabel('Stock Price Change ($)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Percentage change in data
        axes[1, 0].hist(merged_data['data_pct_change'], bins=30, 
                       color='orange', alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Distribution of Data % Changes', fontweight='bold')
        axes[1, 0].set_xlabel('Data % Change')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Stock price percentage change
        axes[1, 1].hist(merged_data['stock_pct_change'], bins=30, 
                       color='red', alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('Distribution of Stock Price % Changes', fontweight='bold')
        axes[1, 1].set_xlabel('Stock Price % Change')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, 'feature_distributions.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {filepath}")
        
        plt.show()
    
    def plot_model_comparison(self, results_df, save=True):
       
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        # Sort by test R2 score
        results_sorted = results_df.sort_values('test_r2', ascending=True)
        
        # R² Score comparison
        axes[0, 0].barh(results_sorted['model_name'], results_sorted['test_r2'], 
                       color='steelblue', alpha=0.8)
        axes[0, 0].set_title('Model Comparison: R² Score', 
                            fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('R² Score')
        axes[0, 0].grid(True, alpha=0.3, axis='x')
        
        # RMSE comparison
        axes[0, 1].barh(results_sorted['model_name'], results_sorted['test_rmse'], 
                       color='coral', alpha=0.8)
        axes[0, 1].set_title('Model Comparison: RMSE', 
                            fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('RMSE')
        axes[0, 1].grid(True, alpha=0.3, axis='x')
        
        # MAE comparison
        axes[1, 0].barh(results_sorted['model_name'], results_sorted['test_mae'], 
                       color='lightgreen', alpha=0.8)
        axes[1, 0].set_title('Model Comparison: MAE', 
                            fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('MAE')
        axes[1, 0].grid(True, alpha=0.3, axis='x')
        
        # MAPE comparison
        axes[1, 1].barh(results_sorted['model_name'], results_sorted['test_mape'], 
                       color='gold', alpha=0.8)
        axes[1, 1].set_title('Model Comparison: MAPE', 
                            fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('MAPE (%)')
        axes[1, 1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, 'model_comparison.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {filepath}")
        
        plt.show()
    
    def plot_predictions(self, y_train, y_train_pred, y_test, y_test_pred, 
                        model_name, dates_train=None, dates_test=None, save=True):
       
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Training set predictions
        if dates_train is not None:
            x_train = dates_train
        else:
            x_train = range(len(y_train))
        
        axes[0].plot(x_train, y_train, label='Actual', 
                    color='blue', linewidth=2, marker='o', markersize=4)
        axes[0].plot(x_train, y_train_pred, label='Predicted', 
                    color='red', linewidth=2, linestyle='--', marker='x', markersize=4)
        axes[0].set_title(f'{model_name}: Training Set Predictions', 
                         fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Date' if dates_train is not None else 'Index')
        axes[0].set_ylabel('Stock Price ($)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Testing set predictions
        if dates_test is not None:
            x_test = dates_test
        else:
            x_test = range(len(y_test))
        
        axes[1].plot(x_test, y_test, label='Actual', 
                    color='blue', linewidth=2, marker='o', markersize=4)
        axes[1].plot(x_test, y_test_pred, label='Predicted', 
                    color='red', linewidth=2, linestyle='--', marker='x', markersize=4)
        axes[1].set_title(f'{model_name}: Testing Set Predictions', 
                         fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Date' if dates_test is not None else 'Index')
        axes[1].set_ylabel('Stock Price ($)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filename = f"predictions_{model_name.replace(' ', '_').lower()}.png"
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {filepath}")
        
        plt.show()
    
    def plot_residuals(self, y_test, y_test_pred, model_name, save=True):
       
        residuals = y_test - y_test_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residual plot
        axes[0].scatter(y_test_pred, residuals, alpha=0.6, color='purple', s=50)
        axes[0].axhline(y=0, color='red', linestyle='--', linewidth=2)
        axes[0].set_title(f'{model_name}: Residual Plot', 
                         fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Predicted Stock Price ($)')
        axes[0].set_ylabel('Residuals ($)')
        axes[0].grid(True, alpha=0.3)
        
        # Residual distribution
        axes[1].hist(residuals, bins=30, color='orange', alpha=0.7, edgecolor='black')
        axes[1].set_title(f'{model_name}: Residual Distribution', 
                         fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Residual ($)')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filename = f"residuals_{model_name.replace(' ', '_').lower()}.png"
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {filepath}")
        
        plt.show()
    
    def plot_feature_importance(self, feature_names, importance_values, 
                               model_name, save=True):
      
        # Create DataFrame and sort
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance_values
        }).sort_values('Importance', ascending=True)
        
        plt.figure(figsize=(10, 6))
        plt.barh(importance_df['Feature'], importance_df['Importance'], 
                color='teal', alpha=0.8)
        plt.title(f'{model_name}: Feature Importance', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        
        if save:
            filename = f"feature_importance_{model_name.replace(' ', '_').lower()}.png"
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {filepath}")
        
        plt.show()


if __name__ == "__main__":
    print("Visualization Module")
    print("This module should be imported and used with processed data and model results.")
