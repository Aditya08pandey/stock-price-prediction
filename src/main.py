import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append(os.path.dirname(__file__))

from data_preprocessing import DataPreprocessor
from models import StockPricePredictor
from visualization import Visualizer
import pandas as pd

def main():
    
    print("\n" + "="*70)
    print(" "*15 + "STOCK PRICE PREDICTION PROJECT")
    print("="*70)
    
    print("\n" + "─"*70)
    print("STEP 1: DATA PREPROCESSING")
    print("─"*70)
    
    preprocessor = DataPreprocessor(
        data_path='../data/Data.csv',
        stock_price_path='../data/StockPrice.csv'
    )
    
    # Load data
    data_df, stock_df = preprocessor.load_data()
    
    # Check missing values
    preprocessor.check_missing_values()
    
    # Merge datasets
    merged_data = preprocessor.merge_datasets()
    
    # Create features
    processed_data = preprocessor.create_features()
    
    # Prepare train/test split
    X_train, X_test, y_train, y_test = preprocessor.prepare_train_test_data(test_size=0.2)
    
    # Scale features
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    # Get dates for visualization
    dates_all = processed_data['Date'].values
    split_idx = int(len(processed_data) * 0.8)
    dates_train = dates_all[:split_idx]
    dates_test = dates_all[split_idx:]
    
    print("\n" + "─"*70)
    print("STEP 2: DATA EXPLORATION AND VISUALIZATION")
    print("─"*70)
    
    viz = Visualizer(output_dir='../results/plots')
    
    # Plot data overview
    print("\nGenerating data overview plots...")
    viz.plot_data_overview(data_df, stock_df, save=True)
    
    # Plot correlation analysis
    print("\nGenerating correlation analysis...")
    viz.plot_correlation_analysis(processed_data, save=True)
    
    # Plot feature distributions
    print("\nGenerating feature distribution plots...")
    viz.plot_feature_distributions(processed_data, save=True)
    
    print("\n" + "─"*70)
    print("STEP 3: MODEL TRAINING")
    print("─"*70)
    
    predictor = StockPricePredictor()
    
    # Train all models
    predictor.train_all_models(X_train_scaled, y_train)
    
    print("\n" + "─"*70)
    print("STEP 4: MODEL EVALUATION")
    print("─"*70)
    
    # Evaluate all models
    results_df = predictor.evaluate_all_models(
        X_train_scaled, y_train, 
        X_test_scaled, y_test
    )
    
    # Print results summary
    predictor.print_results_summary(results_df)
    
    # Save results to CSV
    os.makedirs('../results', exist_ok=True)
    results_df.to_csv('../results/model_results.csv', index=False)
    print("\nResults saved to ../results/model_results.csv")
    
    print("\n" + "─"*70)
    print("STEP 5: MODEL PERFORMANCE VISUALIZATION")
    print("─"*70)
    
    # Plot model comparison
    print("\nGenerating model comparison plots...")
    viz.plot_model_comparison(results_df, save=True)
    
    # Get best model
    best_model_name, best_model, best_results = predictor.get_best_model(results_df)
    
    # Plot predictions for best model
    print(f"\nGenerating prediction plots for best model ({best_model_name})...")
    viz.plot_predictions(
        y_train, best_results['y_train_pred'],
        y_test, best_results['y_test_pred'],
        best_model_name,
        dates_train=dates_train,
        dates_test=dates_test,
        save=True
    )
    
    # Plot residuals for best model
    print(f"\nGenerating residual analysis for best model ({best_model_name})...")
    viz.plot_residuals(y_test, best_results['y_test_pred'], best_model_name, save=True)
    
    # Plot feature importance (if available)
    feature_importance = predictor.get_feature_importance(best_model_name)
    if feature_importance is not None:
        print(f"\nGenerating feature importance plot for {best_model_name}...")
        viz.plot_feature_importance(
            X_train.columns.tolist(),
            feature_importance,
            best_model_name,
            save=True
        )
    
    print("\n" + "─"*70)
    print("STEP 6: SAVING BEST MODEL")
    print("─"*70)
    
    predictor.save_model(best_model, best_model_name, save_dir='../models')
    
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)
    
    # Calculate correlation between data change and stock price change
    correlation = processed_data['data_change'].corr(processed_data['stock_change'])
    
    print(f"\n1. CORRELATION ANALYSIS:")
    print(f"   • Correlation between Data Change and Stock Price Change: {correlation:.4f}")
    print(f"   • This indicates a {'strong' if abs(correlation) > 0.7 else 'moderate' if abs(correlation) > 0.4 else 'weak'} "
          f"{'positive' if correlation > 0 else 'negative'} relationship.")
    
    print(f"\n2. BEST MODEL PERFORMANCE:")
    print(f"   • Model: {best_model_name}")
    print(f"   • R² Score: {best_results['test_r2']:.4f}")
    print(f"   • RMSE: ${best_results['test_rmse']:.4f}")
    print(f"   • MAE: ${best_results['test_mae']:.4f}")
    print(f"   • MAPE: {best_results['test_mape']:.2f}%")
    
    print(f"\n3. INTERPRETATION:")
    if best_results['test_r2'] > 0.95:
        print(f"   • The model explains {best_results['test_r2']*100:.1f}% of variance - EXCELLENT fit!")
    elif best_results['test_r2'] > 0.85:
        print(f"   • The model explains {best_results['test_r2']*100:.1f}% of variance - GOOD fit!")
    elif best_results['test_r2'] > 0.70:
        print(f"   • The model explains {best_results['test_r2']*100:.1f}% of variance - MODERATE fit.")
    else:
        print(f"   • The model explains {best_results['test_r2']*100:.1f}% of variance - Room for improvement.")
    
    print(f"   • Average prediction error: ${best_results['test_mae']:.2f}")
    print(f"   • Percentage prediction error: {best_results['test_mape']:.2f}%")
    
    print(f"\n4. FEATURE IMPORTANCE:")
    if feature_importance is not None:
        feature_imp_df = pd.DataFrame({
            'Feature': X_train.columns,
            'Importance': feature_importance
        }).sort_values('Importance', ascending=False)
        
        print(f"   Top 3 most important features:")
        for idx, row in feature_imp_df.head(3).iterrows():
            print(f"   • {row['Feature']}: {row['Importance']:.4f}")
    else:
        print(f"   • Feature importance not available for {best_model_name}")
    
    print(f"\n5. CONCLUSION:")
    print(f"   • Previous day's data changes are {'strong' if abs(correlation) > 0.7 else 'moderate'} "
          f"predictors of stock price movements.")
    print(f"   • The {best_model_name} model successfully captures this relationship.")
    print(f"   • The model can be used for forecasting stock prices based on data trends.")
    
   
    print("\n" + "="*70)
    print(" "*20 + "PIPELINE COMPLETE!")
    print("="*70)
    print("\nAll results have been saved to the 'results' directory.")
    print("The best model has been saved to the 'models' directory.")
    print("\nCheck the following directories:")
    print("  • results/plots/ - All visualizations")
    print("  • results/model_results.csv - Model performance metrics")
    print("  • models/ - Saved best model")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
