#!/usr/bin/env python3
"""
Corrected House Price Prediction Solution
Fixes the Perceptron and ANN regression issues
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor, VotingRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from tqdm.auto import tqdm

# Neural Network imports
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

def prepare_data():
    """Prepare training data"""
    print("Loading and preparing training data...")
    
    # Load data
    df = pd.read_csv('train.csv')
    Target = 'SalePrice'
    
    # Drop ID column
    df.drop('Id', axis=1, inplace=True)
    
    # Find null columns
    null_cols = []
    for col in df.columns:
        if df[col].isna().sum() > 0:
            null_cols.append(col)
    
    # Drop columns with too many missing values
    df.drop(['LotFrontage', 'Alley', 'MasVnrType', 'FireplaceQu', 'PoolQC', 'Fence', 'MiscFeature'], axis=1, inplace=True)
    removed_features = ['LotFrontage', 'Alley', 'MasVnrType', 'FireplaceQu', 'PoolQC', 'Fence', 'MiscFeature']
    null_cols = [x for x in null_cols if x not in removed_features]
    
    # Separate categorical and numerical columns
    cat_cols = []
    for col in null_cols:
        if df[col].dtype == 'object':
            cat_cols.append(col)
    num_cols = [x for x in null_cols if x not in cat_cols]
    
    # Fill missing values
    for col in cat_cols:
        df[col].fillna(df[col].mode()[0], inplace=True)
    for col in num_cols:
        df[col].fillna(df[col].mean(), inplace=True)
    
    # Encode categorical variables
    df_encoded = pd.get_dummies(df, drop_first=True)
    df_encoded = df_encoded.astype(int)
    
    # Feature selection based on correlation
    corr = df_encoded.corr(numeric_only=True)[Target]
    selected_cols = corr[(corr < -0.2) | (corr > 0.2)].index
    df_encoded = df_encoded[selected_cols]
    
    return df_encoded, Target

def prepare_test_data(df_encoded):
    """Prepare test data with same preprocessing"""
    print("Loading and preparing test data...")
    
    df2 = pd.read_csv("test.csv")
    
    # Store IDs for submission
    test_ids = df2['Id'].copy()
    
    # Find null columns
    null_cols = []
    for col in df2.columns:
        if df2[col].isna().sum() > 0:
            null_cols.append(col)
    
    # Drop same columns as training data
    df2.drop(['LotFrontage', 'Alley', 'MasVnrType', 'FireplaceQu', 'PoolQC', 'Fence', 'MiscFeature'], axis=1, inplace=True)
    removed_features = ['LotFrontage', 'Alley', 'MasVnrType', 'FireplaceQu', 'PoolQC', 'Fence', 'MiscFeature']
    null_cols = [x for x in null_cols if x not in removed_features]
    
    # Separate categorical and numerical columns
    cat_cols = []
    for col in df2.columns:
        if df2[col].dtype == 'object':
            cat_cols.append(col)
    num_cols = [x for x in null_cols if x not in cat_cols]
    
    # Fill missing values
    for col in cat_cols:
        df2[col].fillna(df2[col].mode()[0], inplace=True)
    for col in num_cols:
        df2[col].fillna(df2[col].mean(), inplace=True)
    
    # Drop ID and encode
    df2_encoded = df2.drop('Id', axis=1)
    df2_encoded = pd.get_dummies(df2_encoded, drop_first=True)
    df2_encoded = df2_encoded.astype(int)
    
    # Align columns with training data
    to_keep_cols = [col for col in df_encoded.columns if col != 'SalePrice' and col in df2_encoded.columns]
    df2_encoded = df2_encoded.reindex(columns=to_keep_cols, fill_value=0)
    
    return df2_encoded, test_ids

def create_neural_network(input_dim):
    """Create a proper regression neural network"""
    model = Sequential([
        Dense(128, activation='relu', input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)  # Single output for regression
    ])
    
    # Compile for regression (not classification!)
    model.compile(
        optimizer='adam',
        loss='mse',  # Mean Squared Error for regression
        metrics=['mae']  # Mean Absolute Error
    )
    
    return model

def main():
    """Main function"""
    print("=" * 60)
    print("CORRECTED HOUSE PRICE PREDICTION MODEL")
    print("=" * 60)
    
    # Prepare data
    df_encoded, Target = prepare_data()
    df2_encoded, test_ids = prepare_test_data(df_encoded)
    
    # Split training data
    X_train_full = df_encoded.drop(columns=[Target])
    y_train_full = df_encoded[Target]
    X_test = df2_encoded
    
    X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.2, random_state=42)
    
    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Quick model training (simplified for speed)
    print("\nTraining XGBoost model...")
    xgb_model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )
    xgb_model.fit(X_train, y_train)
    
    # Evaluate XGBoost
    xgb_pred = xgb_model.predict(X_val)
    xgb_rmse = np.sqrt(mean_squared_error(y_val, xgb_pred))
    xgb_r2 = r2_score(y_val, xgb_pred)
    
    print(f"XGBoost - RMSE: {xgb_rmse:.6f}, R²: {xgb_r2:.6f}")
    
    # Train Linear Regression (CORRECTED - instead of Perceptron)
    print("Training Linear Regression...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    
    lr_pred = lr_model.predict(X_val)
    lr_rmse = np.sqrt(mean_squared_error(y_val, lr_pred))
    lr_r2 = r2_score(y_val, lr_pred)
    
    print(f"Linear Regression - RMSE: {lr_rmse:.6f}, R²: {lr_r2:.6f}")
    
    # Train Neural Network (CORRECTED)
    print("Training Neural Network...")
    
    # Scale data for neural network
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Create and train neural network
    nn_model = create_neural_network(X_train_scaled.shape[1])
    
    # Early stopping to prevent overfitting
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    # Train the model
    history = nn_model.fit(
        X_train_scaled, y_train,
        epochs=100,
        batch_size=32,
        validation_data=(X_val_scaled, y_val),
        callbacks=[early_stopping],
        verbose=0
    )
    
    # Evaluate neural network
    nn_val_pred = nn_model.predict(X_val_scaled, verbose=0)
    nn_rmse = np.sqrt(mean_squared_error(y_val, nn_val_pred))
    nn_r2 = r2_score(y_val, nn_val_pred)
    
    print(f"Neural Network - RMSE: {nn_rmse:.6f}, R²: {nn_r2:.6f}")
    
    # Train ensemble
    print("Training ensemble...")
    
    # Retrain on full data
    xgb_model.fit(X_train_full, y_train_full)
    lr_model.fit(X_train_full, y_train_full)
    
    # Scale full data for NN
    X_train_full_scaled = scaler.fit_transform(X_train_full)
    nn_model.fit(X_train_full_scaled, y_train_full, epochs=50, verbose=0)
    
    # Make predictions
    print("Generating predictions...")
    
    # XGBoost predictions
    xgb_test_pred = xgb_model.predict(X_test)
    
    # Linear Regression predictions
    lr_test_pred = lr_model.predict(X_test)
    
    # Neural Network predictions
    nn_test_pred = nn_model.predict(X_test_scaled, verbose=0).flatten()
    
    # Ensemble prediction (average)
    ensemble_pred = (xgb_test_pred + lr_test_pred + nn_test_pred) / 3
    
    # Create submission files
    submissions = {
        'xgboost': xgb_test_pred,
        'linear_regression': lr_test_pred,
        'neural_network': nn_test_pred,
        'ensemble': ensemble_pred
    }
    
    for name, predictions in submissions.items():
        submission = pd.DataFrame({
            'Id': test_ids,
            'SalePrice': predictions
        })
        filename = f'corrected_{name}.csv'
        submission.to_csv(filename, index=False)
        print(f"Saved: {filename}")
    
    print("\n" + "="*60)
    print("CORRECTED MODEL SUMMARY")
    print("="*60)
    print(f"XGBoost RMSE: {xgb_rmse:.6f}")
    print(f"Linear Regression RMSE: {lr_rmse:.6f}")
    print(f"Neural Network RMSE: {nn_rmse:.6f}")
    print("All corrected predictions saved successfully!")
    print("="*60)

if __name__ == "__main__":
    main()