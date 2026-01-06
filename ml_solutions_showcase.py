#!/usr/bin/env python3
"""
ML Solutions Showcase - Visualizations for solution1.ipynb
Displays hyperparameters, model performance, and comprehensive analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('default')
sns.set_palette("husl")

class MLSolutionsShowcase:
    def __init__(self):
        self.setup_plot_style()
        
    def setup_plot_style(self):
        """Setup consistent plot styling"""
        plt.rcParams['figure.figsize'] = (14, 10)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        
    def display_hyperparameters_overview(self):
        """Display comprehensive hyperparameters from solution1.ipynb"""
        
        # Hyperparameters from the notebook
        hyperparameters = {
            'XGBoost': {
                'n_estimators': [300, 500, 800, 1200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 4, 6, 8],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0],
                'gamma': [0, 0.1, 0.3],
                'reg_alpha': [0, 0.1, 1],
                'reg_lambda': [1, 1.5, 2]
            },
            'LightGBM': {
                'n_estimators': [300,l': [     'kerne        
   SVR': {           '      },
   1]
    1, 0.01, 0. [0.001, lpha':  'a            ': {
  so 'Las          ,
        }00]
     10, 50, 11, ': [0.1,       'alpha        ge': {
  Rid   '            },
         1.0]
 .8,6, 0ple': [0.ubsam 's        
       5],h': [3, 4, dept      'max_          0.1],
5, : [0.01, 0.0_rate''learning         ],
        300, 500ors': [200,n_estimat  '     {
         Boosting': radient     'G},
                ]
   rt', 'log2'sqs': ['retu_feaax 'm              ,
 , 2, 4]': [1amples_leaf    'min_s           5, 10],
 ': [2, es_splitsampl   'min_      0],
       e, 10, 20, 3on': [Npth'max_de               800],
  0, 500,ators': [30    'n_estim            est': {
ndomForRa    '   ,
        }     ]
    8, 1.00.7, 0.tree': [lsample_by         'co0],
       0.8, 1.[0.7, subsample':  '           , 20],
    101, th': [-_dep 'max          ],
     0, 7031, 5leaves': [um_          'n
      1],, 0.05, 0..01[0e': rning_rat    'lea         ],
    500, 800