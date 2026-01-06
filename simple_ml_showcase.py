#!/usr/bin/env python3
"""
Simple ML Showcase for House Price Prediction
Demonstrates key ML models with basic hyperparameter tuning and visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler

# Advanced ML
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Deep Learning
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

def load_and_preprocess_data():
    """Load and preprocess the data"""
    print("🔄 Loading and preprocessing data...")
    
    # Load data
    df = pd.read_csv('train.csv')
    print(f"Original data shape: {df.shape}")
    
    # Drop ID and high-null columns
    df.drop(['Id', 'LotFrontage', 'Alley', 'MasVnrType', 'FireplaceQu', 'PoolQC', 'Fence', 'MiscFeature'], 
            axis=1, inplace=True, errors='ignore')
    
    # Simple missing value handling
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown', inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)
    
    # Encode categorical variables
    df_encoded = pd.get_dummies(df, drop_first=True)
    
    # Feature selection based on correlation
    target = 'SalePrice'
    corr = df_encoded.corr(numeric_only=True)[target]
    selected_cols = corr[(corr < -0.3) | (corr > 0.3)].index  # Stricter correlation threshold
    df_final = df_encoded[selected_cols]
    
    print(f"✅ Final data shape: {df_final.shape}")
    return df_final

def create_models():
    """Create ML models with optimized parameters"""
    print("⚙️ Creating ML models...")
    
    models = {
        'XGBoost': XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0
        ),
        'LightGBM': LGBMRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
          _ensembe)
    r2mbl_ense_pred, yor(y_testsolute_erre = mean_abbl  mae_ensemble))
  nsem_pred_est, yy_teed_error(ar_squrt(meansq = np._ensemblese
    rm(X_test)predictg_reg. votine =emblns  y_pred_e
  bleemte ens  # Evalua 
  train)
   _train, y_g_reg.fit(X   votinensemble
   # Train )
    
  s=estimatorsimatorgressor(esttingReeg = Vo_roting
    v:3]]ms())[itemodels.list(ml_del in name, mo model) for (name,mators = [estior
    ting regress vo   # Create
 }
    etwork' 'NeuralN() if k !=temsned_models.in trai, v ik: v for ks = {_model  ml  city)
lior simp NN fcludinge (exnsemblor e fdelsop 3 mo Select t 
    #...")
   semble modelng en Creati   print("🎯el"""
 emble modte ensrea""C  "
  est):st, y_tteain, X_train, y_trdels, X_(trained_moe_ensemblecreatef ls

dained_mode, trlts)Frame(resun pd.Data retur 
   4f}")
   ²: {r2_nn:., Rse_nn:.0f}E: ${rmRMSNetwork - ural rint(f"✅ Ne    pel
_modtwork'] = nnNedels['Neuralined_mo   tra
    })
    2': r2_nn
     'R
    ,ae_nn   'MAE': m     e_nn,
E': rms   'RMS
     lNetwork',: 'Neural'    'Moded({
    sults.appen re 
      d_nn)
pre y_test,score(y_ r2_r2_nn =ed_nn)
    , y_prtest(y_olute_error = mean_abs    mae_nn_nn))
, y_predrror(y_testn_squared_e(meann = np.sqrtrmse_   e=0)
 t, verbost(X_tespredic= nn_model.red_nn y_p NN
    valuate
    # E)
    bose=0
       ver=32,
     _size    batch
    ,hs=50    epoc
    t, y_test),_data=(X_tesion   validat   n,
  traiy__train,         X
it(l.fnn_mode  history = 
  ingearly stoppth  # Train wi)
    
   in.shape[1]k(X_traal_networeur= create_n  nn_model rk...")
  woural Netning Neprint("Traiork
    etwl Ndd Neura 
    # A")
   .4f}}, R²: {r2::.0frmseSE: ${ - RMf"✅ {name}  print(   del
   = mos[name] ed_model train
           
    })r2
        'R2':           ae,
  : m     'MAE'       ,
': rmse      'RMSE
      el': name,    'Mod     ({
   ults.append res 
       )
       ed_test, y_pr r2_score(y   r2 =d)
     st, y_prer(y_tebsolute_erro_a meane =
        mat, y_pred))error(y_tesn_squared_p.sqrt(mea= ne rms        etrics
alculate m
        # C  est)
      _t(X.predicted = model  y_pr      dictions
preke     # Ma     
    in)
   in, y_tra_trael.fit(X   mod
      Train model       # 
 ")
       me}...ining {narint(f"Tra   p    items():
 dels. momodel in  for name, 
  = {}
    ined_models  tra   = []
 ults  res  
  ls...")
  modeating evaluining and "🔍 Tra print(
   els"""od all mteevaluand ""Train a "   y_test):
 rain,_tX_test, ys, X_train, els(modelate_modalul

def eveturn modee'])
    rtrics=['mas='mse', me los='adam',e(optimizerodel.compil m  
    ])
  nse(1)
     De,
      t(0.2)  Dropou     ,
 ='relu')tivationac Dense(32, 
       opout(0.3),  Dr     'relu'),
 tivation=se(64, ac    Den.3),
       Dropout(0  ,)),
   e=(input_dim, input_shapation='relu'8, activnse(12        Dequential([
 model = Se 
      ")
work...eural netating nint("🧠 Cre   pr""
 l network"simple neura a ""Create"m):
    k(input_diortw_neneuralf create_
deurn models
  
    ret)
    }
  ax_iter=5000ha=0.1, m Lasso(alpLasso':,
        'a=10)alphe': Ridge(idg     'R  ),
       state=42
   random_         
  ple=0.8,bsam        su=0.05,
    ng_rate   learni         
5,pth=    max_de,
        300_estimators=  n     or(
     ssRegreoostingradientB: Goosting'GradientB,
        '2
        )state=4   random_     t',
    ='sqrmax_features          t=5,
  amples_spli_s        min=10,
    ax_depth     m   s=500,
    atorim    n_estr(
        essoestRegrFor: RandomomForest'   'Rand
         ),ity=-1
      verbos