#!/usr/bin/env python3
"""
Fast Machine Learning Pipeline for House Price Prediction
Optimized version with reduced hyperparameter search for faster execution
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from tqdm.auto import tqdm
import os
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor, VotingRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Advanced ML Libraries
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Deep Learning
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class FastHousePriceMLPipeline:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_estimators = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_and_preprocess_data(self):
        """Load and preprocess training data"""
        print("🔄 Loading and preprocessing training data...")
        
        # Load training data
        df = pd.read_csv('train.csv')
        print(f"Training data shape: {df.shape}")
        
        # Remove ID column
        df.drop('Id', axis=1, inplace=True)
        
        # Handle missing values - simplified approach
        print("📊 Handling missing values...")
        
        # Drop columns with too many missing values
        high_null_cols = ['LotFrontage', 'Alley', 'MasVnrType', 'FireplaceQu', 'PoolQC', 'Fence', 'MiscFeature']
        df.drop(high_null_cols, axis=1, inplace=True)
        
        # Fill remaining missing values
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown', inplace=True)
            else:
                df[col].fillna(df[col].median(), inplace=True)
        
        print(f"✅ Missing values handled. Final shape: {df.shape}")
        
        # Encode categorical variables
        print("🔢 Encoding categorical variables...")
        df_encoded = pd.get_dummies(df, drop_first=True)
        df_encoded = df_encoded.astype(int)
        
        # Feature selection based on correlation
        print("🎯 Performing feature selection...")
        target = 'SalePrice'
        corr = df_encoded.corr(numeric_only=True)[target]
        selected_cols = corr[(corr < -0.2) | (corr > 0.2)].index
        df_encoded = df_encoded[selected_cols]
        
        print(f"✅ Selected {len(selected_cols)} features based on correlation > 0.2")
        
        return df_encoded
    
    def setup_fast_models(self):
        """Setup models with reduced hyperparameter grids for faster execution"""
        print("⚙️ Setting up models with optimized hyperparameter grids...")
        
        # Reduced parameter grids for faster execution
        models_config = [
            ("XGBoost", XGBRegressor(objective="reg:squarederror", random_state=42, verbosity=0), {
                "n_estimators": [300, 500],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 6],
                "subsample": [0.8, 1.0]
            }),
            ("LightGBM", LGBMRegressor(random_state=42, verbosity=-1), {
                "n_estimators": [300, 500],
                "learning_rate": [0.05, 0.1],
                "num_leaves": [31, 50],
                "max_depth": [10, 20]
            }),
            ("RandomForest", RandomForestRegressor(random_state=42), {
                "n_estimators": [300, 500],
                "max_depth": [10, 20],
                "min_samples_split": [2, 5],
                "max_features": ["sqrt"]
            }),
            ("GradientBoosting", GradientBoostingRegressor(random_state=42), {
                "n_estimators": [200, 300],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 5]
            }),
            ("Ridge", Ridge(), {
                "alpha": [1, 10, 100]
            }),
            ("Lasso", Lasso(max_iter=5000), {
                "alpha": [0.01, 0.1, 1]
            })
        ]
        
        return models_config
    
    def run_fast_hyperparameter_tuning(self, models_config):
        """Run faster hyperparameter tuning with GridSearch"""
        print("🔍 Starting fast hyperparameter tuning...")
        
        results_data = {
            "Model": [],
            "RMSE": [],
            "MAE": [],
            "R2": [],
            "Best_Params": []
        }
        
        for name, model, params in tqdm(models_config, desc="🔍 Model Tuning Progress", unit="model"):
            print(f"\n🔧 Tuning {name}...")
            
            # Grid Search with reduced CV folds
            gs = GridSearchCV(
                estimator=model,
                param_grid=params,
                cv=3,  # Reduced from 5 to 3 for speed
                scoring="neg_root_mean_squared_error",
                n_jobs=-1
            )
            
            gs.fit(self.X_train, self.y_train)
            
            # Get best model and make predictions
            best_model = gs.best_estimator_
            y_pred = best_model.predict(self.X_test)
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)
            
            # Store results
            results_data["Model"].append(name)
            results_data["RMSE"].append(rmse)
            results_data["MAE"].append(mae)
            results_data["R2"].append(r2)
            results_data["Best_Params"].append(gs.best_params_)
            
            # Store best estimator
            self.best_estimators[name] = best_model
            
            print(f"✅ {name} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.4f}")
        
        # Create results DataFrame
        results_df = pd.DataFrame(results_data)
        results_df = results_df.sort_values("RMSE").reset_index(drop=True)
        
        return results_df
    
    def create_ensemble_models(self, results_df):
        """Create ensemble models using top performers"""
        print("🎯 Creating ensemble models...")
        
        # Select top 3 models for ensemble (faster)
        top_models = results_df.head(3)
        
        base_learners = []
        for _, row in top_models.iterrows():
            model_name = row['Model']
            if model_name in self.best_estimators:
                base_learners.append((model_name.lower(), self.best_estimators[model_name]))
        
        # Simple meta learner
        meta_learner = Ridge(alpha=1.0)
        
        # Stacking Regressor
        stacking_reg = StackingRegressor(
            estimators=base_learners,
            final_estimator=meta_learner,
            cv=3,  # Reduced CV folds
            n_jobs=-1
        )
        
        # Voting Regressor
        voting_reg = VotingRegressor(
            estimators=base_learners,
            n_jobs=-1
        )
        
        # Fit ensemble models
        print("🔧 Training ensemble models...")
        stacking_reg.fit(self.X_train, self.y_train)
        voting_reg.fit(self.X_train, self.y_train)
        
        # Evaluate ensemble models
        ensemble_results = []
        
        for name, model in [("Stacking", stacking_reg), ("Voting", voting_reg)]:
            y_pred = model.predict(self.X_test)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)
            
            ensemble_results.append({
                "Model": name,
                "RMSE": rmse,
                "MAE": mae,
                "R2": r2,
                "Best_Params": "Ensemble"
            })
            
            self.best_estimators[name] = model
            print(f"✅ {name} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.4f}")
        
        return ensemble_results
    
    def create_simple_neural_network(self):
        """Create and train a simple neural network"""
        print("🧠 Creating simple neural network...")
        
        # Simple model for faster training
        model = Sequential([
            Dense(64, activation='relu', input_shape=(self.X_train.shape[1],)),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        # Train with early stopping
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        
        history = model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_test, self.y_test),
            epochs=50,  # Reduced epochs
            batch_size=32,
            callbacks=[early_stopping],
            verbose=0
        )
        
        # Evaluate
        y_pred = model.predict(self.X_test, verbose=0)
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        mae = mean_absolute_error(self.y_test, y_pred)
        r2 = r2_score(self.y_test, y_pred)
        
        print(f"✅ Neural Network - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.4f}")
        
        self.best_estimators["NeuralNetwork"] = model
        
        return {
            "Model": "NeuralNetwork",
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
            "Best_Params": "Deep Learning"
        }
    
    def visualize_results(self, results_df, ensemble_results, nn_result):
        """Create comprehensive visualizations"""
        print("📊 Creating visualizations...")
        
        # Combine all results
        all_results = pd.concat([
            results_df,
            pd.DataFrame(ensemble_results),
            pd.DataFrame([nn_result])
        ], ignore_index=True)
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('House Price Prediction - ML Models Performance', fontsize=16, fontweight='bold')
        
        # 1. RMSE Comparison
        sorted_results = all_results.sort_values('RMSE')
        colors = plt.cm.viridis(np.linspace(0, 1, len(sorted_results)))
        bars1 = axes[0, 0].barh(sorted_results['Model'], sorted_results['RMSE'], color=colors)
        axes[0, 0].set_title('Model Performance - RMSE (Lower is Better)')
        axes[0, 0].set_xlabel('RMSE ($)')
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars1, sorted_results['RMSE'])):
            axes[0, 0].text(value + 500, bar.get_y() + bar.get_height()/2, 
                           f'{value:.0f}', ha='left', va='center', fontsize=9)
        
        # 2. R² Comparison
        sorted_r2 = all_results.sort_values('R2', ascending=False)
        colors2 = plt.cm.plasma(np.linspace(0, 1, len(sorted_r2)))
        bars2 = axes[0, 1].barh(sorted_r2['Model'], sorted_r2['R2'], color=colors2)
        axes[0, 1].set_title('Model Performance - R² Score (Higher is Better)')
        axes[0, 1].set_xlabel('R² Score')
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars2, sorted_r2['R2'])):
            axes[0, 1].text(value + 0.01, bar.get_y() + bar.get_height()/2, 
                           f'{value:.3f}', ha='left', va='center', fontsize=9)
        
        # 3. RMSE vs R² Scatter
        scatter = axes[1, 0].scatter(all_results['RMSE'], all_results['R2'], 
                                   s=150, alpha=0.7, c=range(len(all_results)), cmap='tab10')
        for i, model in enumerate(all_results['Model']):
            axes[1, 0].annotate(model, (all_results['RMSE'].iloc[i], all_results['R2'].iloc[i]),
                               xytext=(5, 5), textcoords='offset points', fontsize=8)
        axes[1, 0].set_title('RMSE vs R² Trade-off')
        axes[1, 0].set_xlabel('RMSE ($)')
        axes[1, 0].set_ylabel('R² Score')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Performance Summary Table
        axes[1, 1].axis('tight')
        axes[1, 1].axis('off')
        
        # Top 5 models summary
        top_5 = all_results.nsmallest(5, 'RMSE')[['Model', 'RMSE', 'MAE', 'R2']]
        table_data = []
        for _, row in top_5.iterrows():
            table_data.append([
                row['Model'],
                f"${row['RMSE']:.0f}",
                f"${row['MAE']:.0f}",
                f"{row['R2']:.4f}"
            ])
        
        table = axes[1, 1].table(
            cellText=table_data,
            colLabels=['Model', 'RMSE', 'MAE', 'R²'],
            cellLoc='center',
            loc='center',
            colColours=['lightblue']*4
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.8)
        axes[1, 1].set_title('Top 5 Models Performance Summary', pad=20)
        
        plt.tight_layout()
        plt.savefig('fast_ml_models_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return all_results
    
    def prepare_test_data_and_predict(self):
        """Prepare test data and generate predictions"""
        print("🔄 Preparing test data and generating predictions...")
        
        # Load test data
        df_test = pd.read_csv("test.csv")
        test_ids = df_test['Id'].copy()
        
        # Apply same preprocessing
        high_null_cols = ['LotFrontage', 'Alley', 'MasVnrType', 'FireplaceQu', 'PoolQC', 'Fence', 'MiscFeature']
        df_test.drop(high_null_cols + ['Id'], axis=1, inplace=True)
        
        # Fill missing values
        for col in df_test.columns:
            if df_test[col].dtype == 'object':
                df_test[col].fillna(df_test[col].mode()[0] if len(df_test[col].mode()) > 0 else 'Unknown', inplace=True)
            else:
                df_test[col].fillna(df_test[col].median(), inplace=True)
        
        # Encode
        df_test_encoded = pd.get_dummies(df_test, drop_first=True)
        df_test_encoded = df_test_encoded.astype(int)
        
        # Align columns with training data
        X_test_final = df_test_encoded.reindex(columns=self.X_train.columns, fill_value=0)
        
        # Generate predictions
        predictions = {}
        for model_name, model in self.best_estimators.items():
            if model_name == "NeuralNetwork":
                pred = model.predict(X_test_final, verbose=0).flatten()
            else:
                pred = model.predict(X_test_final)
            
            predictions[model_name] = pred
            
            # Save predictions
            result_df = pd.DataFrame({
                'Id': test_ids,
                'SalePrice': pred
            })
            result_df.to_csv(f'Fast_{model_name}_predictions.csv', index=False)
            print(f"✅ Saved predictions for {model_name}")
        
        return predictions
    
    def run_fast_pipeline(self):
        """Run the complete fast ML pipeline"""
        print("🚀 Starting Fast ML Pipeline for House Price Prediction")
        print("=" * 70)
        
        # 1. Load and preprocess data
        df_encoded = self.load_and_preprocess_data()
        
        # 2. Split data
        X = df_encoded.drop(columns=['SalePrice'])
        y = df_encoded['SalePrice']
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"📊 Data split - Train: {self.X_train.shape}, Test: {self.X_test.shape}")
        
        # 3. Setup models
        models_config = self.setup_fast_models()
        
        # 4. Run fast hyperparameter tuning
        results_df = self.run_fast_hyperparameter_tuning(models_config)
        
        # 5. Create ensemble models
        ensemble_results = self.create_ensemble_models(results_df)
        
        # 6. Create neural network
        nn_result = self.create_simple_neural_network()
        
        # 7. Visualize results
        all_results = self.visualize_results(results_df, ensemble_results, nn_result)
        
        # 8. Save results
        all_results.to_csv('fast_ml_results.csv', index=False)
        print("✅ Results saved to 'fast_ml_results.csv'")
        
        # 9. Generate predictions
        predictions = self.prepare_test_data_and_predict()
        
        # 10. Print summary
        print("\n" + "=" * 70)
        print("🎉 FAST PIPELINE COMPLETE!")
        print("=" * 70)
        print(f"📈 Best Model: {all_results.iloc[0]['Model']}")
        print(f"🎯 Best RMSE: ${all_results.iloc[0]['RMSE']:.0f}")
        print(f"📊 Best R²: {all_results.iloc[0]['R2']:.4f}")
        print(f"📁 Generated {len(predictions)} prediction files")
        
        # Show hyperparameters of best model
        best_model_name = all_results.iloc[0]['Model']
        if best_model_name in results_df['Model'].values:
            best_params = results_df[results_df['Model'] == best_model_name]['Best_Params'].iloc[0]
            print(f"🔧 Best Hyperparameters: {best_params}")
        
        return all_results, predictions

def main():
    """Main execution function"""
    pipeline = FastHousePriceMLPipeline()
    results, predictions = pipeline.run_fast_pipeline()
    
    print("\n🎊 Fast ML Pipeline completed! Check the generated files for results and predictions.")

if __name__ == "__main__":
    main()