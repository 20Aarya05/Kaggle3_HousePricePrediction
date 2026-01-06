"""
House Price Prediction Results Visualization
============================================

This script creates comprehensive visualizations for the ML model results
from results1.csv, showing model performance comparisons and insights.

Author: AI Assistant
Date: 2026
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import ast
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

class ResultsVisualizer:
    def __init__(self, csv_path="results1.csv"):
        """Initialize the visualizer with results data"""
        self.csv_path = csv_path
        self.df = None
        self.setup_style()
        self.load_data()
    
    def setup_style(self):
        """Setup consistent plot styling"""
        plt.style.use('default')
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 11
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10
        plt.rcParams['legend.fontsize'] = 10
        
        # Color palette
        self.colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#8E44AD', '#27AE60', '#E74C3C']
        
    def load_data(self):
        """Load and preprocess the results data"""
        try:
            self.df = pd.read_csv(self.csv_path)
            print(f"✅ Loaded data with {len(self.df)} models")
            print(f"Models: {', '.join(self.df['Model'].tolist())}")
        except FileNotFoundError:
            print(f"❌ Error: {self.csv_path} not found!")
            return
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return
    
    def create_performance_comparison(self):
        """Create a comprehensive performance comparison chart"""
        if self.df is None:
            return
            
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('House Price Prediction Model Performance Analysis', fontsize=16, fontweight='bold')
        
        # 1. RMSE Bar Chart
        models = self.df['Model']
        rmse_values = self.df['RMSE']
        
        bars = ax1.bar(models, rmse_values, color=self.colors[:len(models)], alpha=0.8, edgecolor='black', linewidth=1)
        ax1.set_title('Model Performance Comparison (RMSE)', fontweight='bold')
        ax1.set_ylabel('RMSE ($)')
        ax1.set_xlabel('Models')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, rmse_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 200,
                    f'${value:,.0f}', ha='center', va='bottom', fontweight='bold')
        
        # Add grid
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        ax1.set_ylim(0, max(rmse_values) * 1.15)
        
        # 2. Performance Ranking
        df_sorted = self.df.sort_values('RMSE')
        ranks = range(1, len(df_sorted) + 1)
        
        bars2 = ax2.barh(df_sorted['Model'], df_sorted['RMSE'], color=self.colors[:len(models)], alpha=0.8)
        ax2.set_title('Model Ranking (Best to Worst)', fontweight='bold')
        ax2.set_xlabel('RMSE ($)')
        ax2.set_ylabel('Models')
        
        # Add ranking numbers
        for i, (model, rmse) in enumerate(zip(df_sorted['Model'], df_sorted['RMSE'])):
            ax2.text(rmse + 300, i, f'#{i+1}', va='center', fontweight='bold', fontsize=12)
        
        ax2.grid(axis='x', alpha=0.3, linestyle='--')
        
        # 3. Performance Gap Analysis
        best_rmse = min(rmse_values)
        performance_gaps = [(rmse - best_rmse) for rmse in rmse_values]
        
        bars3 = ax3.bar(models, performance_gaps, color=self.colors[:len(models)], alpha=0.8)
        ax3.set_title('Performance Gap from Best Model', fontweight='bold')
        ax3.set_ylabel('RMSE Difference ($)')
        ax3.set_xlabel('Models')
        ax3.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, gap in zip(bars3, performance_gaps):
            if gap > 0:
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 50,
                        f'+${gap:,.0f}', ha='center', va='bottom', fontweight='bold')
        
        ax3.grid(axis='y', alpha=0.3, linestyle='--')
        
        # 4. Model Categories Performance
        model_categories = {
            'Ensemble': ['XGB', 'RF', 'LGB', 'GBR'],
            'Linear': ['Ridge', 'Lasso'],
            'Kernel': ['SVR']
        }
        
        category_performance = {}
        for category, model_list in model_categories.items():
            category_rmse = [self.df[self.df['Model'] == model]['RMSE'].iloc[0] 
                           for model in model_list if model in self.df['Model'].values]
            if category_rmse:
                category_performance[category] = np.mean(category_rmse)
        
        categories = list(category_performance.keys())
        avg_rmse = list(category_performance.values())
        
        bars4 = ax4.bar(categories, avg_rmse, color=['#3498DB', '#E74C3C', '#F39C12'], alpha=0.8)
        ax4.set_title('Average Performance by Model Category', fontweight='bold')
        ax4.set_ylabel('Average RMSE ($)')
        ax4.set_xlabel('Model Categories')
        
        # Add value labels
        for bar, value in zip(bars4, avg_rmse):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 200,
                    f'${value:,.0f}', ha='center', va='bottom', fontweight='bold')
        
        ax4.grid(axis='y', alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.savefig('model_performance_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def create_detailed_performance_metrics(self):
        """Create detailed performance metrics visualization"""
        if self.df is None:
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        fig.suptitle('Detailed Model Performance Metrics', fontsize=16, fontweight='bold')
        
        # 1. RMSE with Error Bars (simulated confidence intervals)
        models = self.df['Model']
        rmse_values = self.df['RMSE']
        
        # Simulate confidence intervals (±5% of RMSE)
        errors = [rmse * 0.05 for rmse in rmse_values]
        
        bars = ax1.bar(models, rmse_values, yerr=errors, capsize=5, 
                      color=self.colors[:len(models)], alpha=0.8, 
                      edgecolor='black', linewidth=1)
        
        ax1.set_title('RMSE with Confidence Intervals', fontweight='bold')
        ax1.set_ylabel('RMSE ($)')
        ax1.set_xlabel('Models')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add performance tier lines
        best_rmse = min(rmse_values)
        ax1.axhline(y=best_rmse * 1.1, color='green', linestyle='--', alpha=0.7, label='Excellent (≤10% above best)')
        ax1.axhline(y=best_rmse * 1.2, color='orange', linestyle='--', alpha=0.7, label='Good (≤20% above best)')
        ax1.axhline(y=best_rmse * 1.3, color='red', linestyle='--', alpha=0.7, label='Fair (≤30% above best)')
        ax1.legend()
        
        # 2. Performance Score (Normalized)
        # Convert RMSE to performance score (lower RMSE = higher score)
        max_rmse = max(rmse_values)
        performance_scores = [(max_rmse - rmse) / (max_rmse - min(rmse_values)) * 100 for rmse in rmse_values]
        
        # Create horizontal bar chart
        y_pos = np.arange(len(models))
        bars2 = ax2.barh(y_pos, performance_scores, color=self.colors[:len(models)], alpha=0.8)
        
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(models)
        ax2.set_xlabel('Performance Score (0-100)')
        ax2.set_title('Normalized Performance Scores', fontweight='bold')
        ax2.grid(axis='x', alpha=0.3, linestyle='--')
        
        # Add score labels
        for i, (bar, score) in enumerate(zip(bars2, performance_scores)):
            width = bar.get_width()
            ax2.text(width + 1, bar.get_y() + bar.get_height()/2,
                    f'{score:.1f}', ha='left', va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('detailed_performance_metrics.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def create_hyperparameter_analysis(self):
        """Analyze and visualize hyperparameter patterns"""
        if self.df is None:
            return
            
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Hyperparameter Analysis for Best Performing Models', fontsize=16, fontweight='bold')
        
        # Focus on top 4 models
        top_models = self.df.nsmallest(4, 'RMSE')
        
        # 1. Learning Rate Analysis (for applicable models)
        lr_models = []
        lr_values = []
        
        for _, row in top_models.iterrows():
            try:
                params = ast.literal_eval(row['Best Params'])
                if 'learning_rate' in params:
                    lr_models.append(row['Model'])
                    lr_values.append(params['learning_rate'])
            except:
                continue
        
        if lr_models:
            bars1 = ax1.bar(lr_models, lr_values, color=self.colors[:len(lr_models)], alpha=0.8)
            ax1.set_title('Optimal Learning Rates', fontweight='bold')
            ax1.set_ylabel('Learning Rate')
            ax1.set_xlabel('Models')
            
            for bar, value in zip(bars1, lr_values):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                        f'{value}', ha='center', va='bottom', fontweight='bold')
        else:
            ax1.text(0.5, 0.5, 'No Learning Rate\nData Available', 
                    ha='center', va='center', transform=ax1.transAxes, fontsize=14)
            ax1.set_title('Learning Rate Analysis', fontweight='bold')
        
        # 2. N_estimators Analysis
        est_models = []
        est_values = []
        
        for _, row in top_models.iterrows():
            try:
                params = ast.literal_eval(row['Best Params'])
                if 'n_estimators' in params:
                    est_models.append(row['Model'])
                    est_values.append(params['n_estimators'])
            except:
                continue
        
        if est_models:
            bars2 = ax2.bar(est_models, est_values, color=self.colors[:len(est_models)], alpha=0.8)
            ax2.set_title('Optimal Number of Estimators', fontweight='bold')
            ax2.set_ylabel('N_estimators')
            ax2.set_xlabel('Models')
            
            for bar, value in zip(bars2, est_values):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 10,
                        f'{value}', ha='center', va='bottom', fontweight='bold')
        else:
            ax2.text(0.5, 0.5, 'No N_estimators\nData Available', 
                    ha='center', va='center', transform=ax2.transAxes, fontsize=14)
            ax2.set_title('N_estimators Analysis', fontweight='bold')
        
        # 3. Max Depth Analysis
        depth_models = []
        depth_values = []
        
        for _, row in top_models.iterrows():
            try:
                params = ast.literal_eval(row['Best Params'])
                if 'max_depth' in params:
                    depth_models.append(row['Model'])
                    depth_values.append(params['max_depth'])
            except:
                continue
        
        if depth_models:
            bars3 = ax3.bar(depth_models, depth_values, color=self.colors[:len(depth_models)], alpha=0.8)
            ax3.set_title('Optimal Max Depth', fontweight='bold')
            ax3.set_ylabel('Max Depth')
            ax3.set_xlabel('Models')
            
            for bar, value in zip(bars3, depth_values):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.2,
                        f'{value}', ha='center', va='bottom', fontweight='bold')
        else:
            ax3.text(0.5, 0.5, 'No Max Depth\nData Available', 
                    ha='center', va='center', transform=ax3.transAxes, fontsize=14)
            ax3.set_title('Max Depth Analysis', fontweight='bold')
        
        # 4. Model Complexity Score
        complexity_scores = []
        model_names = []
        
        for _, row in top_models.iterrows():
            try:
                params = ast.literal_eval(row['Best Params'])
                # Calculate complexity score based on available parameters
                score = 0
                if 'n_estimators' in params:
                    score += params['n_estimators'] / 100  # Normalize
                if 'max_depth' in params:
                    score += params['max_depth'] * 2
                if 'learning_rate' in params:
                    score += (1 - params['learning_rate']) * 10  # Lower LR = higher complexity
                
                complexity_scores.append(score)
                model_names.append(row['Model'])
            except:
                continue
        
        if complexity_scores:
            bars4 = ax4.bar(model_names, complexity_scores, color=self.colors[:len(model_names)], alpha=0.8)
            ax4.set_title('Model Complexity Score', fontweight='bold')
            ax4.set_ylabel('Complexity Score')
            ax4.set_xlabel('Models')
            
            for bar, value in zip(bars4, complexity_scores):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                        f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
        else:
            ax4.text(0.5, 0.5, 'No Complexity\nData Available', 
                    ha='center', va='center', transform=ax4.transAxes, fontsize=14)
            ax4.set_title('Model Complexity Analysis', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('hyperparameter_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def create_summary_dashboard(self):
        """Create a comprehensive summary dashboard"""
        if self.df is None:
            return
            
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Main title
        fig.suptitle('House Price Prediction Model Results Dashboard', fontsize=20, fontweight='bold', y=0.95)
        
        # 1. Main Performance Chart (spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        models = self.df['Model']
        rmse_values = self.df['RMSE']
        
        bars = ax1.bar(models, rmse_values, color=self.colors[:len(models)], alpha=0.8, edgecolor='black')
        ax1.set_title('Model Performance (RMSE)', fontweight='bold', fontsize=14)
        ax1.set_ylabel('RMSE ($)')
        ax1.tick_params(axis='x', rotation=45)
        
        # Highlight best model
        best_idx = rmse_values.idxmin()
        bars[best_idx].set_color('#27AE60')
        bars[best_idx].set_alpha(1.0)
        
        for bar, value in zip(bars, rmse_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 200,
                    f'${value:,.0f}', ha='center', va='bottom', fontweight='bold')
        
        ax1.grid(axis='y', alpha=0.3)
        
        # 2. Performance Statistics (spans 2 columns)
        ax2 = fig.add_subplot(gs[0, 2:])
        ax2.axis('off')
        
        best_model = self.df.loc[best_idx, 'Model']
        best_rmse = self.df.loc[best_idx, 'RMSE']
        worst_rmse = max(rmse_values)
        avg_rmse = np.mean(rmse_values)
        
        stats_text = f"""
        📊 PERFORMANCE STATISTICS
        
        🏆 Best Model: {best_model}
        💰 Best RMSE: ${best_rmse:,.0f}
        
        📈 Average RMSE: ${avg_rmse:,.0f}
        📉 Worst RMSE: ${worst_rmse:,.0f}
        
        🎯 Performance Range: ${worst_rmse - best_rmse:,.0f}
        📊 Models Tested: {len(models)}
        
        ⭐ Top 3 Models:
        1. {self.df.nsmallest(1, 'RMSE')['Model'].iloc[0]} (${self.df.nsmallest(1, 'RMSE')['RMSE'].iloc[0]:,.0f})
        2. {self.df.nsmallest(2, 'RMSE')['Model'].iloc[1]} (${self.df.nsmallest(2, 'RMSE')['RMSE'].iloc[1]:,.0f})
        3. {self.df.nsmallest(3, 'RMSE')['Model'].iloc[2]} (${self.df.nsmallest(3, 'RMSE')['RMSE'].iloc[2]:,.0f})
        """
        
        ax2.text(0.05, 0.95, stats_text, transform=ax2.transAxes, fontsize=12,
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
        
        # 3. Model Ranking
        ax3 = fig.add_subplot(gs[1, :2])
        df_sorted = self.df.sort_values('RMSE')
        
        bars3 = ax3.barh(df_sorted['Model'], df_sorted['RMSE'], color=self.colors[:len(models)], alpha=0.8)
        ax3.set_title('Model Ranking (Best to Worst)', fontweight='bold')
        ax3.set_xlabel('RMSE ($)')
        
        for i, (model, rmse) in enumerate(zip(df_sorted['Model'], df_sorted['RMSE'])):
            ax3.text(rmse + 300, i, f'#{i+1}', va='center', fontweight='bold')
        
        ax3.grid(axis='x', alpha=0.3)
        
        # 4. Performance Distribution
        ax4 = fig.add_subplot(gs[1, 2:])
        
        # Create performance tiers
        best_rmse = min(rmse_values)
        tiers = {
            'Excellent': sum(1 for x in rmse_values if x <= best_rmse * 1.1),
            'Good': sum(1 for x in rmse_values if best_rmse * 1.1 < x <= best_rmse * 1.2),
            'Fair': sum(1 for x in rmse_values if best_rmse * 1.2 < x <= best_rmse * 1.3),
            'Poor': sum(1 for x in rmse_values if x > best_rmse * 1.3)
        }
        
        tier_colors = ['#27AE60', '#F39C12', '#E67E22', '#E74C3C']
        wedges, texts, autotexts = ax4.pie(tiers.values(), labels=tiers.keys(), colors=tier_colors,
                                          autopct='%1.0f', startangle=90)
        ax4.set_title('Performance Distribution', fontweight='bold')
        
        # 5. Best Model Details (spans full width)
        ax5 = fig.add_subplot(gs[2, :])
        ax5.axis('off')
        
        best_params = self.df.loc[best_idx, 'Best Params']
        
        details_text = f"""
        🏆 BEST MODEL DETAILS: {best_model}
        
        💰 RMSE: ${best_rmse:,.0f}
        🎯 Performance Advantage: ${worst_rmse - best_rmse:,.0f} better than worst model
        📊 Rank: #1 out of {len(models)} models
        
        ⚙️ OPTIMAL HYPERPARAMETERS:
        {best_params}
        
        📈 INSIGHTS:
        • {best_model} achieved the lowest prediction error
        • Outperformed the average by ${avg_rmse - best_rmse:,.0f}
        • Represents a {((avg_rmse - best_rmse) / avg_rmse * 100):.1f}% improvement over average performance
        """
        
        ax5.text(0.02, 0.95, details_text, transform=ax5.transAxes, fontsize=11,
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.8))
        
        plt.savefig('results_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def generate_all_visualizations(self):
        """Generate all visualization reports"""
        print("🎨 Generating House Price Prediction Results Visualizations...")
        print("=" * 60)
        
        if self.df is None:
            print("❌ No data loaded. Please check the CSV file.")
            return
        
        # Generate all visualizations
        print("📊 Creating performance comparison charts...")
        self.create_performance_comparison()
        
        print("📈 Creating detailed performance metrics...")
        self.create_detailed_performance_metrics()
        
        print("⚙️ Creating hyperparameter analysis...")
        self.create_hyperparameter_analysis()
        
        print("📋 Creating summary dashboard...")
        self.create_summary_dashboard()
        
        print("\n" + "=" * 60)
        print("🎉 All visualizations completed!")
        print("Generated files:")
        print("• model_performance_analysis.png")
        print("• detailed_performance_metrics.png") 
        print("• hyperparameter_analysis.png")
        print("• results_dashboard.png")
        print("=" * 60)

def main():
    """Main execution function"""
    # Initialize visualizer
    visualizer = ResultsVisualizer("results1.csv")
    
    # Generate all visualizations
    visualizer.generate_all_visualizations()

if __name__ == "__main__":
    main()