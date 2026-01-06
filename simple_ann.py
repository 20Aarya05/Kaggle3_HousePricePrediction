#!/usr/bin/env python3
"""
Simple Deep Learning ANN for House Price Prediction
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, r2_score

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

def prepare_data():
    """Prepare data for ANN"""
    print("Loading and preprocessing data...")
    
    # Load data
    df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    test_ids = test_df['Id'].copy()
    
    # Combine for preprocessing
    all_data = pd.concat([df.drop('SalePrice', axis=1), test_df], ignore_index=True)
    all_data = all_data.drop('Id', axis=1)
    
    # Handle missing values
    numerical_features = all_data.select_dtypes(include=[np.number]).columns
    for col in numerical_features:
        all_data[col].fillna(all_data[col].median(), inplace=True)
    
    categorical_features = all_data.select_dtypes(include=['object']).columns
    for col in categorical_features:
        all_data[col].fillna(all_data[col].mode()[0], inplace=True)
    
    # Feature engineering
    all_data['TotalSF'] = all_data['1stFlrSF'] + all_data['2ndFlrSF'] + all_data['TotalBsmtSF']
    all_data['TotalBathrooms'] = all_data['FullBath'] + 0.5 * all_data['HalfBath'] + all_data['BsmtFullBath'] + 0.5 * all_data['BsmtHalfBath']
    all_data['HouseAge'] = all_data['YrSold'] - all_data['YearBuilt']
    all_data['OverallScore'] = all_data['OverallQual'] * all_data['OverallCond']
    
    # One-hot encode
    all_data_encoded = pd.get_dummies(all_data, drop_first=True)
    
    # Split back
    n_train = len(df)
    X_train_full = all_data_encoded[:n_train]
    X_test = all_data_encoded[n_train:]
    y_train_full = df['SalePrice']
    
    return X_train_full, y_train_full, X_test, test_ids

def create_ann_model(input_dim):
    """Create ANN model"""
    model = Sequential([
        Dense(512, activation='relu', input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        
        Dense(64, activation='relu'),
        Dropout(0.2),
        
        Dense(32, activation='relu'),
        Dropout(0.1),
        
        Dense(1, activation='linear')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def main():
    """Main function"""
    print("=" * 50)
    print("DEEP LEARNING ANN FOR HOUSE PRICES")
    print("=" * 50)
    
    # Prepare data
    X_train_full, y_train_full, X_test, test_ids = prepare_data()
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training samples: {X_train_scaled.shape[0]}")
    print(f"Features: {X_train_scaled.shape[1]}")
    print(f"Validation samples: {X_val_scaled.shape[0]}")
    
    # Create and train model
    print("\nCreating ANN model...")
    model = create_ann_model(X_train_scaled.shape[1])
    
    print("Model architecture:")
    model.summary()
    
    print("\nTraining ANN...")
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    )
    
    # Train model
    history = model.fit(
        X_train_scaled, y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=150,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=1
    )
    
    # Evaluate model
    print("\nEvaluating model...")
    val_predictions = model.predict(X_val_scaled, verbose=0)
    
    rmse = np.sqrt(mean_squared_error(y_val, val_predictions))
    r2 = r2_score(y_val, val_predictions)
    
    print(f"Validation RMSE: {rmse:.2f}")
    print(f"Validation R²: {r2:.4f}")
    
    # Retrain on full data
    print("\nRetraining on full dataset...")
    X_full_scaled = scaler.fit_transform(X_train_full)
    
    final_model = create_ann_model(X_full_scaled.shape[1])
    final_model.fit(
        X_full_scaled, y_train_full,
        epochs=100,
        batch_size=32,
        verbose=0
    )
    
    # Make predictions
    print("Generating predictions...")
    X_test_scaled = scaler.transform(X_test)
    predictions = final_model.predict(X_test_scaled, verbose=0).flatten()
    
    # Create submission
    submission = pd.DataFrame({
        'Id': test_ids,
        'SalePrice': predictions
    })
    
    submission.to_csv('ann_deep_learning_predictions.csv', index=False)
    
    print("\n" + "="*50)
    print("ANN DEEP LEARNING RESULTS")
    print("="*50)
    print(f"Validation RMSE: {rmse:.2f}")
    print(f"Validation R²: {r2:.4f}")
    print(f"Predictions saved: ann_deep_learning_predictions.csv")
    print(f"Total predictions: {len(predictions)}")
    print(f"Price range: ${predictions.min():.0f} - ${predictions.max():.0f}")
    print("="*50)
    
    return final_model, submission

if __name__ == "__main__":
    model, submission = main()