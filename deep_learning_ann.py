#!/usr/bin/env python3
"""
Advanced Deep Learning ANN for House Price Prediction
Using TensorFlow/Keras with advanced neural network techniques
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Deep Learning imports
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l1_l2

# ML imports
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def prepare_data():
    """Prepare and preprocess the data"""
    print("Loading and preprocessing data...")
    
    # Load training data
    df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    
    # Store test IDs
    test_ids = test_df['Id'].copy()
    
    # Combine for preprocessing
    all_data = pd.concat([df.drop('SalePrice', axis=1), test_df], ignore_index=True)
    
    # Drop ID column
    all_data = all_data.drop('Id', axis=1)
    
    # Handle missing values
    # Numerical features - fill with median
    numerical_features = all_data.select_dtypes(include=[np.number]).columns
    for col in numerical_features:
        all_data[col].fillna(all_data[col].median(), inplace=True)
    
    # Categorical features - fill with mode
    categorical_features = all_data.select_dtypes(include=['object']).columns
    for col in categorical_features:
        all_data[col].fillna(all_data[col].mode()[0], inplace=True)
    
    # Feature engineering
    print("Applying feature engineering...")
    
    # Create new features
    all_data['TotalSF'] = all_data['1stFlrSF'] + all_data['2ndFlrSF'] + all_data['TotalBsmtSF']
    all_data['TotalBathrooms'] = all_data['FullBath'] + 0.5 * all_data['HalfBath'] + all_data['BsmtFullBath'] + 0.5 * all_data['BsmtHalfBath']
    all_data['TotalPorchSF'] = all_data['OpenPorchSF'] + all_data['EnclosedPorch'] + all_data['3SsnPorch'] + all_data['ScreenPorch']
    all_data['HouseAge'] = all_data['YrSold'] - all_data['YearBuilt']
    all_data['RemodAge'] = all_data['YrSold'] - all_data['YearRemodAdd']
    all_data['GarageAge'] = all_data['YrSold'] - all_data['GarageYrBlt']
    all_data['GarageAge'].fillna(0, inplace=True)
    
    # Quality features
    all_data['OverallScore'] = all_data['OverallQual'] * all_data['OverallCond']
    all_data['QualityIndex'] = all_data['OverallQual'] + all_data['OverallCond']
    
    # Area ratios
    all_data['LivLotRatio'] = all_data['GrLivArea'] / all_data['LotArea']
    all_data['GarageRatio'] = all_data['GarageArea'] / all_data['GrLivArea']
    all_data['GarageRatio'].fillna(0, inplace=True)
    
    # One-hot encode categorical variables
    all_data_encoded = pd.get_dummies(all_data, drop_first=True)
    
    # Split back into train and test
    n_train = len(df)
    X_train_full = all_data_encoded[:n_train]
    X_test = all_data_encoded[n_train:]
    y_train_full = df['SalePrice']
    
    print(f"Features created: {X_train_full.shape[1]}")
    print(f"Training samples: {X_train_full.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    
    return X_train_full, y_train_full, X_test, test_ids

def create_advanced_ann(input_dim, learning_rate=0.001):
    """Create an advanced ANN architecture"""
    
    # Input layer
    inputs = Input(shape=(input_dim,))
    
    # First hidden layer with batch normalization
    x = Dense(512, activation='relu', kernel_regularizer=l1_l2(l1=0.01, l2=0.01))(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    
    # Second hidden layer
    x = Dense(256, activation='relu', kernel_regularizer=l1_l2(l1=0.01, l2=0.01))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    
    # Third hidden layer
    x = Dense(128, activation='relu', kernel_regularizer=l1_l2(l1=0.01, l2=0.01))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    
    # Fourth hidden layer
    x = Dense(64, activation='relu', kernel_regularizer=l1_l2(l1=0.01, l2=0.01))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    
    # Fifth hidden layer
    x = Dense(32, activation='relu')(x)
    x = Dropout(0.1)(x)
    
    # Output layer
    outputs = Dense(1, activation='linear')(x)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs)
    
    # Compile model
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=['mae']
    )
    
    return model

def create_simple_ann(input_dim):
    """Create a simpler ANN for comparison"""
    model = Sequential([
        Dense(256, activation='relu', input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1, activation='linear')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def create_deep_ann(input_dim):
    """Create a deeper ANN with more layers"""
    model = Sequential([
        Dense(1024, activation='relu', input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.4),
        
        Dense(512, activation='relu'),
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
        
        Dense(16, activation='relu'),
        Dense(1, activation='linear')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def train_ann_model(model, X_train, y_train, X_val, y_val, model_name, epochs=200):
    """Train an ANN model with callbacks"""
    
    print(f"\nTraining {model_name}...")
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=30,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=15,
        min_lr=1e-7,
        verbose=1
    )
    
    checkpoint = ModelCheckpoint(
        f'{model_name}_best.h5',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stopping, reduce_lr, checkpoint],
        verbose=1
    )
    
    return model, history

def evaluate_model(model, X_val, y_val, model_name):
    """Evaluate model performance"""
    
    # Make predictions
    y_pred = model.predict(X_val, verbose=0)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    mae = mean_absolute_error(y_val, y_pred)
    r2 = r2_score(y_val, y_pred)
    
    print(f"\n{model_name} Performance:")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"R²: {r2:.4f}")
    
    return rmse, mae, r2

def plot_training_history(history, model_name):
    """Plot training history"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss plot
    ax1.plot(history.history['loss'], label='Training Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_title(f'{model_name} - Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # MAE plot
    ax2.plot(history.history['mae'], label='Training MAE')
    ax2.plot(history.history['val_mae'], label='Validation MAE')
    ax2.set_title(f'{model_name} - MAE')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(f'{model_name}_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function"""
    print("=" * 70)
    print("ADVANCED DEEP LEARNING ANN FOR HOUSE PRICE PREDICTION")
    print("=" * 70)
    
    # Prepare data
    X_train_full, y_train_full, X_test, test_ids = prepare_data()
    
    # Split training data
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, 
        test_size=0.2, 
        random_state=42
    )
    
    # Scale features
    print("\nScaling features...")
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    X_train_full_scaled = scaler.fit_transform(X_train_full)
    
    print(f"Training set: {X_train_scaled.shape}")
    print(f"Validation set: {X_val_scaled.shape}")
    print(f"Test set: {X_test_scaled.shape}")
    
    # Create models
    input_dim = X_train_scaled.shape[1]
    
    models = {
        'Advanced_ANN': create_advanced_ann(input_dim),
        'Simple_ANN': create_simple_ann(input_dim),
        'Deep_ANN': create_deep_ann(input_dim)
    }
    
    # Train and evaluate models
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"\n{'-'*50}")
        print(f"Training {name}")
        print(f"{'-'*50}")
        
        # Train model
        trained_model, history = train_ann_model(
            model, X_train_scaled, y_train, X_val_scaled, y_val, name
        )
        
        # Evaluate model
        rmse, mae, r2 = evaluate_model(trained_model, X_val_scaled, y_val, name)
        
        # Store results
        results[name] = {'RMSE': rmse, 'MAE': mae, 'R²': r2}
        trained_models[name] = trained_model
        
        # Plot training history
        plot_training_history(history, name)
    
    # Compare models
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    
    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values('RMSE')
    print(results_df)
    
    # Select best model
    best_model_name = results_df.index[0]
    best_model = trained_models[best_model_name]
    
    print(f"\nBest Model: {best_model_name}")
    print(f"Best RMSE: {results_df.loc[best_model_name, 'RMSE']:.2f}")
    
    # Retrain best model on full data
    print(f"\nRetraining {best_model_name} on full training data...")
    
    if best_model_name == 'Advanced_ANN':
        final_model = create_advanced_ann(input_dim)
    elif best_model_name == 'Simple_ANN':
        final_model = create_simple_ann(input_dim)
    else:
        final_model = create_deep_ann(input_dim)
    
    # Train on full data
    early_stopping = EarlyStopping(monitor='loss', patience=20, restore_best_weights=True)
    
    final_model.fit(
        X_train_full_scaled, y_train_full,
        epochs=150,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=1
    )
    
    # Make predictions
    print("\nGenerating predictions...")
    predictions = final_model.predict(X_test_scaled, verbose=0).flatten()
    
    # Create submission file
    submission = pd.DataFrame({
        'Id': test_ids,
        'SalePrice': predictions
    })
    
    submission_filename = f'ann_predictions_{best_model_name.lower()}.csv'
    submission.to_csv(submission_filename, index=False)
    
    # Also create ensemble of all models
    print("Creating ensemble predictions...")
    
    ensemble_predictions = np.zeros(len(X_test_scaled))
    
    for name, model in trained_models.items():
        # Retrain each model on full data
        if name == 'Advanced_ANN':
            full_model = create_advanced_ann(input_dim)
        elif name == 'Simple_ANN':
            full_model = create_simple_ann(input_dim)
        else:
            full_model = create_deep_ann(input_dim)
        
        full_model.fit(X_train_full_scaled, y_train_full, epochs=100, batch_size=32, verbose=0)
        pred = full_model.predict(X_test_scaled, verbose=0).flatten()
        ensemble_predictions += pred
    
    ensemble_predictions /= len(trained_models)
    
    # Save ensemble predictions
    ensemble_submission = pd.DataFrame({
        'Id': test_ids,
        'SalePrice': ensemble_predictions
    })
    
    ensemble_submission.to_csv('ann_ensemble_predictions.csv', index=False)
    
    # Save results
    results_df.to_csv('ann_model_comparison.csv')
    
    print("\n" + "="*70)
    print("DEEP LEARNING ANN SUMMARY")
    print("="*70)
    print(f"Best Model: {best_model_name}")
    print(f"Best Validation RMSE: {results_df.loc[best_model_name, 'RMSE']:.2f}")
    print(f"Best Validation R²: {results_df.loc[best_model_name, 'R²']:.4f}")
    print(f"Individual Predictions: {submission_filename}")
    print(f"Ensemble Predictions: ann_ensemble_predictions.csv")
    print(f"Model Comparison: ann_model_comparison.csv")
    print("="*70)
    
    return final_model, submission

if __name__ == "__main__":
    model, submission = main()