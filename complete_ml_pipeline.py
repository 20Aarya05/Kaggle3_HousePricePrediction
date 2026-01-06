#!/usr/bin/env python3
"""
Complete Machine Learning Pipeline for House Price Prediction
Implements all ML models from solution1.ipynb with hyperparameter tuning and visualization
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
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor, VotingRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Advanced ML Libraries
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Deep Learning
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class HousePriceMLPipeline:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_estimators = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.test_data = None
        
    def load_and_preprocess_data(self):
        """Load and preprocess training data"""
        print("🔄 Loading and preprocessing training data...")
        
        # Load training data
        df = pd.read_csv('train.csv')
        print(f"Training data shape: {df.shape}")
        
        # Remove ID column
        df.drop('Id', axis=1, inplace=True)
        
        # Handle missing values
        print("📊 Handling missing values...")
        null_cols = [col for col in df.columns if df[col].isna().sum() > 0]
        
        # Drop columns with too many missing values
        high_null_cols = ['LotFrontage', 'Alley', 'MasVnrType', 'FireplaceQu', 'PoolQC', 'Fence', 'MiscFeature']
        df.drop(high_null_cols, axis=1, inplace=True)
        
        # Update null columns list
        null_cols = [col for col in null_cols if col not in high_null_cols]
        
        # Separate categorical and numerical columns
        cat_cols = [col for col in null_cols if df[col].dtype == 'object']
        num_cols = [col for col in null_cols if col not in cat_cols]
        
        # Fill missing values
        for col in cat_cols:
            df[col].fillna(df[col].mode()[0], inplace=True)
        for col in num_cols:
            df[col].fillna(df[col].mean(), inplace=True)
            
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
    
    def prepare_test_data(self):
        """Load and preprocess test data"""
        print("🔄 Loading and preprocessing test data...")
        
        df2 = pd.read_csv("test.csv")
        test_ids = df2['Id'].copy()
        
        # Apply same preprocessing as training data
        high_null_cols = ['LotFrontage', 'Alley', 'MasVnrType', 'FireplaceQu', 'PoolQC', 'Fence', 'MiscFeature']
        df2.drop(high_null_cols, axis=1, inplace=True)
        
        # Handle missing values
        null_cols = [col for col in df2.columns if df2[col].isna().sum() > 0]
        cat_cols = [col for col in df2.columns if df2[col].dtype == 'object']
        num_cols = [col for col in null_cols if col not in cat_cols]
        
        for col in cat_cols:
            if col in df2.columns:
                df2[col].fillna(df2[col].mode()[0] if len(df2[col].mode()) > 0 else 'Unknown', inplace=True)
        for col in num_cols:
            if col in df2.columns:
                df2[col].fillna(df2[col].mean(), inplace=True)
        
        # Remove ID and encode
        df2_encoded = df2.drop('Id', axis=1)
        df2_encoded = pd.get_dummies(df2_encoded, drop_first=True)
        df2_encoded = df2_encoded.astype(int)
        
        print(f"✅ Test data preprocessed. Shape: {df2_encoded.shape}")
        
        return df2_encoded, test_ids
    
    def setup_models_and_params(self):
        """Setup all models with their hyperparameter grids"""
        print("⚙️ Setting up models and hyperparameter grids...")
        
        # XGBoost
        xgb_params = {
            "n_estimators": [300, 500, 800, 1200],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 4, 6, 8],
            "subsample": [0.6, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "gamma": [0, 0.1, 0.3],
            "reg_alpha": [0, 0.1, 1],
            "reg_lambda": [1, 1.5, 2]
        }
        
        # LightGBM
        lgb_params = {
            "n_estimators": [300, 500, 800],
            "learning_rate": [0.01, 0.05, 0.1],
            "num_leaves": [31, 50, 70],
            "max_depth": [-1, 10, 20],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0]
        }
        
        # Random Forest
        rf_params = {
            "n_estimators": [300, 500, 800],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2"]
        }
        
        # Gradient Boosting
        gbr_params = {
            "n_estimators": [200, 300, 500],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 4, 5],
            "subsample": [0.6, 0.8, 1.0]
        }
        
        # Ridge Regression
        ridge_params = {
            "alpha": [0.1, 1, 10, 50, 100]
        }
        
        # Lasso Regression
        lasso_params = {
            "alpha": [0.001, 0.01, 0.1, 1]
        }
        
        # SVR
        svr_params = {
            "svr__kernel": ["rbf", "linear"],
            "svr__C": [0.1, 1, 10, 50, 100],
            "svr__epsilon": [0.01, 0.05, 0.1, 0.2],
            "svr__gamma": ["scale", "auto"]
        }
        
        # Model definitions
        models_config = [
            ("XGBoost", XGBRegressor(objective="reg:squarederror", random_state=42, verbosity=0), xgb_params),
            ("LightGBM", LGBMRegressor(random_state=42, verbosity=-1), lgb_params),
            ("RandomForest", RandomForestRegressor(random_state=42), rf_params),
            ("GradientBoosting", GradientBoostingRegressor(random_state=42), gbr_params),
            ("Ridge", Ridge(), ridge_params),
            ("Lasso", Lasso(max_iter=5000), lasso_params),
            ("SVR", Pipeline([("scaler", StandardScaler()), ("svr", SVR())]), svr_params)
        ]
        
        return models_config
    
    def run_hyperparameter_tuning(self, models_config):
        """Run hyperparameter tuning for all models"""
        print("🔍 Starting hyperparameter tuning...")
        
        results_data = {
            "Model": [],
            "RMSE": [],
            "MAE": [],
            "R2": [],
            "Best_Params": []
        }
        
        for name, model, params in tqdm(models_config, desc="🔍 Model Tuning Progress", unit="model"):
            print(f"\n🔧 Tuning {name}...")
            
            # Randomized Search
            rs = RandomizedSearchCV(
                estimator=model,
                param_distributions=params,
                n_iter=50,  # Reduced for faster execution
                cv=5,
                scoring="neg_root_mean_squared_error",
                random_state=42,
                n_jobs=-1
            )
            
            rs.fit(self.X_train, self.y_train)
            
            # Get best model and make predictions
            best_model = rs.best_estimator_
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
            results_data["Best_Params"].append(rs.best_params_)
            
            # Store best estimator
            self.best_estimators[name] = best_model
            
            print(f"✅ {name} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.4f}")
        
        # Create results DataFrame
        results_df = pd.DataFrame(results_data)
        results_df = results_df.sort_values("RMSE").reset_index(drop=True)
        
        return results_df
    
    def create_ensemble_models(self, results_df):
        """Create ensemble models using best performers"""
        print("🎯 Creating ensemble models...")
        
        # Select top 5 models for ensemble
        top_models = results_df.head(5)
        
        base_learners = []
        for _, row in top_models.iterrows():
            model_name = row['Model']
            if model_name in self.best_estimators:
                base_learners.append((model_name.lower(), self.best_estimators[model_name]))
        
        # Meta learner (use best performing model)
        best_model_name = results_df.iloc[0]['Model']
        meta_learner = self.best_estimators[best_model_name]
        
        # Stacking Regressor
        stacking_reg = StackingRegressor(
            estimators=base_learners,
            final_estimator=meta_learner,
            cv=5,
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
    
    def create_neural_network(self):
        """Create and train neural network model"""
        print("🧠 Creating neural network model...")
        
        # Create model
        model = Sequential([
            Dense(128, activation='relu', input_shape=(self.X_train.shape[1],)),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)  # Linear output for regression
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-7)
        ]
        
        # Train model
        history = model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_test, self.y_test),
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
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
        
        # Create visualization dashboard
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('House Price Prediction - Model Performance Analysis', fontsize=16, fontweight='bold')
        
        # 1. RMSE Comparison
        sorted_results = all_results.sort_values('RMSE')
        axes[0, 0].barh(sorted_results['Model'], sorted_results['RMSE'], color='skyblue')
        axes[0, 0].set_title('Model Performance - RMSE (Lower is Better)')
        axes[0, 0].set_xlabel('RMSE')
        
        # 2. R² Comparison
        sorted_r2 = all_results.sort_values('R2', ascending=False)
        axes[0, 1].barh(sorted_r2['Model'], sorted_r2['R2'], color='lightgreen')
        axes[0, 1].set_title('Model Performance - R² Score (Higher is Better)')
        axes[0, 1].set_xlabel('R² Score')
        
        # 3. RMSE vs R² Scatter
        axes[1, 0].scatter(all_results['RMSE'], all_results['R2'], s=100, alpha=0.7)
        for i, model in enumerate(all_results['Model']):
            axes[1, 0].annotate(model, (all_results['RMSE'].iloc[i], all_results['R2'].iloc[i]),
                               xytext=(5, 5), textcoords='offset points', fontsize=8)
        axes[1, 0].set_title('RMSE vs R² Trade-off')
        axes[1, 0].set_xlabel('RMSE')
        axes[1, 0].set_ylabel('R² Score')
        
        # 4. Performance Summary Table
        axes[1, 1].axis('tight')
        axes[1, 1].axis('off')
        
        # Top 5 models summary
        top_5 = all_results.nsmallest(5, 'RMSE')[['Model', 'RMSE', 'MAE', 'R2']]
        table_data = []
        for _, row in top_5.iterrows():
            table_data.append([
                row['Model'],
                f"{row['RMSE']:.2f}",
                f"{row['MAE']:.2f}",
                f"{row['R2']:.4f}"
            ])
        
        table = axes[1, 1].table(
            cellText=table_data,
            colLabels=['Model', 'RMSE', 'MAE', 'R²'],
            cellLoc='center',
            loc='center'
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        axes[1, 1].set_title('Top 5 Models Performance Summary')
        
        plt.tight_layout()
        plt.savefig('ml_models_performance_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return all_results
    
    def generate_predictions(self, test_data, test_ids):
        """Generate predictions for all models"""
        print("🎯 Generating final predictions...")
        
        # Align test data columns with training data
        X_test_final = test_data.reindex(columns=self.X_train.columns, fill_value=0)
        
        predictions = {}
        
        # Generate predictions for each model
        for model_name, model in self.best_estimators.items():
            if model_name == "NeuralNetwork":
                pred = model.predict(X_test_final, verbose=0).flatten()
            else:
                pred = model.predict(X_test_final)
            
            predictions[model_name] = pred
            
            # Save individual predictions
            result_df = pd.DataFrame({
                'Id': test_ids,
                'SalePrice': pred
            })
            result_df.to_csv(f'Final_{model_name.lower()}.csv', index=False)
            print(f"✅ Saved predictions for {model_name}")
        
        return predictions
    
    def run_complete_pipeline(self):
        """Run the complete ML pipeline"""
        print("🚀 Starting Complete ML Pipeline for House Price Prediction")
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
        models_config = self.setup_models_and_params()
        
        # 4. Run hyperparameter tuning
        results_df = self.run_hyperparameter_tuning(models_config)
        
        # 5. Create ensemble models
        ensemble_results = self.create_ensemble_models(results_df)
        
        # 6. Create neural network
        nn_result = self.create_neural_network()
        
        # 7. Visualize results
        all_results = self.visualize_results(results_df, ensemble_results, nn_result)
        
        # 8. Save results
        all_results.to_csv('complete_ml_results.csv', index=False)
        print("✅ Results saved to 'complete_ml_results.csv'")
        
        # 9. Prepare test data and generate predictions
        test_data, test_ids = self.prepare_test_data()
        predictions = self.generate_predictions(test_data, test_ids)
        
        # 10. Print summary
        print("\n" + "=" * 70)
        print("🎉 PIPELINE COMPLETE!")
        print("=" * 70)
        print(f"📈 Best Model: {all_results.iloc[0]['Model']}")
        print(f"🎯 Best RMSE: {all_results.iloc[0]['RMSE']:.2f}")
        print(f"📊 Best R²: {all_results.iloc[0]['R2']:.4f}")
        print(f"📁 Generated {len(predictions)} prediction files")
        
        return all_results, predictions

def main():
    """Main execution function"""
    pipeline = HousePriceMLPipeline()
    results, predictions = pipeline.run_complete_pipeline()
    
    print("\n🎊 All done! Check the generated files for results and predictions.")

if __name__ == "__main__":
    main()