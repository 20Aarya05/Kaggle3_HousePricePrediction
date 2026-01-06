"""
Quick Results Summary and Insights
==================================

This script provides a quick text-based summary of the model results
from results1.csv with key insights and recommendations.
"""

import pandas as pd
import ast

def analyze_results():
    """Analyze and summarize the model results"""
    
    # Load data
    df = pd.read_csv("results1.csv")
    
    print("🏆 HOUSE PRICE PREDICTION MODEL RESULTS SUMMARY")
    print("=" * 55)
    
    # Basic statistics
    print(f"\n📊 OVERVIEW:")
    print(f"• Total models tested: {len(df)}")
    print(f"• Best RMSE: ${df['RMSE'].min():,.0f}")
    print(f"• Worst RMSE: ${df['RMSE'].max():,.0f}")
    print(f"• Average RMSE: ${df['RMSE'].mean():,.0f}")
    print(f"• Performance range: ${df['RMSE'].max() - df['RMSE'].min():,.0f}")
    
    # Model ranking
    print(f"\n🥇 MODEL RANKING:")
    df_sorted = df.sort_values('RMSE')
    for i, (_, row) in enumerate(df_sorted.iterrows(), 1):
        performance_gap = row['RMSE'] - df['RMSE'].min()
        print(f"{i}. {row['Model']:<8} - RMSE: ${row['RMSE']:>8,.0f} (+${performance_gap:>6,.0f})")
    
    # Best model analysis
    best_model = df_sorted.iloc[0]
    print(f"\n🏆 BEST MODEL ANALYSIS:")
    print(f"• Model: {best_model['Model']}")
    print(f"• RMSE: ${best_model['RMSE']:,.0f}")
    
    try:
        best_params = ast.literal_eval(best_model['Best Params'])
        print(f"• Key parameters:")
        for param, value in best_params.items():
            print(f"  - {param}: {value}")
    except:
        print(f"• Parameters: {best_model['Best Params']}")
    
    # Performance insights
    print(f"\n💡 KEY INSIGHTS:")
    
    # Ensemble vs Linear comparison
    ensemble_models = ['XGB', 'RF', 'LGB', 'GBR']
    linear_models = ['Ridge', 'Lasso']
    
    ensemble_rmse = df[df['Model'].isin(ensemble_models)]['RMSE'].mean()
    linear_rmse = df[df['Model'].isin(linear_models)]['RMSE'].mean()
    
    print(f"• Ensemble models avg RMSE: ${ensemble_rmse:,.0f}")
    print(f"• Linear models avg RMSE: ${linear_rmse:,.0f}")
    print(f"• Ensemble advantage: ${linear_rmse - ensemble_rmse:,.0f} ({((linear_rmse - ensemble_rmse)/linear_rmse*100):.1f}% better)")
    
    # Top 3 performance gap
    top3_avg = df_sorted.head(3)['RMSE'].mean()
    bottom3_avg = df_sorted.tail(3)['RMSE'].mean()
    print(f"• Top 3 models avg: ${top3_avg:,.0f}")
    print(f"• Bottom 3 models avg: ${bottom3_avg:,.0f}")
    print(f"• Performance gap: ${bottom3_avg - top3_avg:,.0f}")
    
    # Model recommendations
    print(f"\n🎯 RECOMMENDATIONS:")
    print(f"• Primary choice: {best_model['Model']} (best overall performance)")
    
    second_best = df_sorted.iloc[1]
    gap = second_best['RMSE'] - best_model['RMSE']
    print(f"• Alternative: {second_best['Model']} (only ${gap:,.0f} worse, {gap/best_model['RMSE']*100:.1f}% difference)")
    
    if gap < 2000:
        print(f"• Consider ensemble: Small gap suggests both models could be combined")
    
    # Avoid recommendations
    worst_model = df_sorted.iloc[-1]
    worst_gap = worst_model['RMSE'] - best_model['RMSE']
    print(f"• Avoid: {worst_model['Model']} ({worst_gap/best_model['RMSE']*100:.1f}% worse than best)")
    
    print(f"\n📈 PERFORMANCE TIERS:")
    best_rmse = df['RMSE'].min()
    
    excellent = df[df['RMSE'] <= best_rmse * 1.1]
    good = df[(df['RMSE'] > best_rmse * 1.1) & (df['RMSE'] <= best_rmse * 1.2)]
    fair = df[(df['RMSE'] > best_rmse * 1.2) & (df['RMSE'] <= best_rmse * 1.3)]
    poor = df[df['RMSE'] > best_rmse * 1.3]
    
    print(f"• Excellent (≤10% above best): {len(excellent)} models - {list(excellent['Model'])}")
    print(f"• Good (10-20% above best): {len(good)} models - {list(good['Model'])}")
    print(f"• Fair (20-30% above best): {len(fair)} models - {list(fair['Model'])}")
    print(f"• Poor (>30% above best): {len(poor)} models - {list(poor['Model'])}")
    
    print(f"\n🔍 HYPERPARAMETER INSIGHTS:")
    
    # Analyze common patterns in top performers
    top3 = df_sorted.head(3)
    
    learning_rates = []
    n_estimators = []
    max_depths = []
    
    for _, row in top3.iterrows():
        try:
            params = ast.literal_eval(row['Best Params'])
            if 'learning_rate' in params:
                learning_rates.append(params['learning_rate'])
            if 'n_estimators' in params:
                n_estimators.append(params['n_estimators'])
            if 'max_depth' in params:
                max_depths.append(params['max_depth'])
        except:
            continue
    
    if learning_rates:
        print(f"• Top models prefer learning_rate: {learning_rates} (avg: {sum(learning_rates)/len(learning_rates):.3f})")
    if n_estimators:
        print(f"• Top models prefer n_estimators: {n_estimators} (avg: {sum(n_estimators)/len(n_estimators):.0f})")
    if max_depths:
        print(f"• Top models prefer max_depth: {max_depths} (avg: {sum(max_depths)/len(max_depths):.1f})")
    
    print(f"\n📊 GENERATED VISUALIZATIONS:")
    print(f"• model_performance_analysis.png - Comprehensive performance comparison")
    print(f"• detailed_performance_metrics.png - Detailed metrics with confidence intervals")
    print(f"• hyperparameter_analysis.png - Hyperparameter optimization insights")
    print(f"• results_dashboard.png - Executive summary dashboard")
    
    print(f"\n" + "=" * 55)

if __name__ == "__main__":
    analyze_results()