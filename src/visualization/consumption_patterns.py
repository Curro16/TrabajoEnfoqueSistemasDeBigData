"""
Consumption Patterns Visualization
Generates insightful plots for sales patterns and trends
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional, List
import logging
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class ConsumptionPatternVisualizer:
    """
    Visualizes consumption patterns including:
    - Time series decomposition
    - Seasonal patterns
    - Promotional impact
    - Forecast vs actual comparison
    """
    
    def __init__(self, figsize: tuple = (12, 6)):
        self.figsize = figsize
        logger.info("ConsumptionPatternVisualizer initialized")
    
    def plot_time_series(self, df: pd.DataFrame, date_col: str = 'date',
                        value_col: str = 'sales_quantity',
                        title: str = "Sales Time Series",
                        save_path: Optional[str] = None):
        """
        Plot time series of sales data
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(df[date_col], df[value_col], linewidth=1, alpha=0.7)
        ax.set_xlabel('Date')
        ax.set_ylabel('Sales Quantity')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(range(len(df)), df[value_col], 1)
        p = np.poly1d(z)
        ax.plot(df[date_col], p(range(len(df))), "r--", alpha=0.8, label=f'Trend (slope: {z[0]:.2f})')
        
        ax.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
        return fig
    
    def plot_seasonal_patterns(self, df: pd.DataFrame, date_col: str = 'date',
                               value_col: str = 'sales_quantity',
                               save_path: Optional[str] = None):
        """
        Visualize seasonal patterns (day of week, month, quarter)
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Day of week pattern
        df['day_of_week'] = pd.to_datetime(df[date_col]).dt.dayofweek
        dow_avg = df.groupby('day_of_week')[value_col].mean()
        axes[0, 0].bar(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], dow_avg)
        axes[0, 0].set_title('Average Sales by Day of Week')
        axes[0, 0].set_xlabel('Day')
        axes[0, 0].set_ylabel('Average Sales')
        
        # Month pattern
        df['month'] = pd.to_datetime(df[date_col]).dt.month
        month_avg = df.groupby('month')[value_col].mean()
        axes[0, 1].bar(range(1, 13), month_avg)
        axes[0, 1].set_title('Average Sales by Month')
        axes[0, 1].set_xlabel('Month')
        axes[0, 1].set_ylabel('Average Sales')
        
        # Hour pattern (if available, else skip)
        if 'hour' in df.columns:
            hour_avg = df.groupby('hour')[value_col].mean()
            axes[1, 0].plot(hour_avg.index, hour_avg.values, marker='o')
            axes[1, 0].set_title('Average Sales by Hour')
            axes[1, 0].set_xlabel('Hour')
            axes[1, 0].set_ylabel('Average Sales')
        else:
            axes[1, 0].text(0.5, 0.5, 'Hour data not available', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Hourly Pattern (Data not available)')
        
        # Box plot by day of week
        sns.boxplot(x='day_of_week', y=value_col, data=df, ax=axes[1, 1])
        axes[1, 1].set_title('Sales Distribution by Day of Week')
        axes[1, 1].set_xlabel('Day of Week')
        axes[1, 1].set_ylabel('Sales Quantity')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
        return fig
    
    def plot_forecast_vs_actual(self, actual: pd.Series, forecast: pd.Series,
                                 dates: pd.Series, title: str = "Forecast vs Actual",
                                 save_path: Optional[str] = None):
        """
        Compare forecasted values with actual values
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(dates, actual, label='Actual', linewidth=2, alpha=0.7)
        ax.plot(dates, forecast, label='Forecast', linewidth=2, alpha=0.7, linestyle='--')
        ax.fill_between(dates, forecast * 0.85, forecast * 1.15, 
                        alpha=0.2, label='Confidence Interval (85-115%)')
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Sales Quantity')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
        return fig
    
    def plot_promotion_impact(self, df: pd.DataFrame, date_col: str = 'date',
                              value_col: str = 'sales_quantity',
                              promo_col: str = 'is_discounted',
                              save_path: Optional[str] = None):
        """
        Analyze and visualize impact of promotions on sales
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Comparison of sales with/without promotion
        if promo_col in df.columns:
            promo_impact = df.groupby(promo_col)[value_col].agg(['mean', 'std', 'count'])
            
            axes[0].bar(['No Promotion', 'With Promotion'], 
                       [promo_impact.loc[0, 'mean'], promo_impact.loc[1, 'mean']],
                       yerr=[promo_impact.loc[0, 'std'], promo_impact.loc[1, 'std']],
                       capsize=10)
            axes[0].set_title('Average Sales: Promotion vs No Promotion')
            axes[0].set_ylabel('Average Sales Quantity')
            
            # Box plot comparison
            data_to_plot = [df[df[promo_col] == 0][value_col],
                           df[df[promo_col] == 1][value_col]]
            axes[1].boxplot(data_to_plot, labels=['No Promotion', 'With Promotion'])
            axes[1].set_title('Sales Distribution Comparison')
            axes[1].set_ylabel('Sales Quantity')
            
            # Calculate lift
            lift = (promo_impact.loc[1, 'mean'] - promo_impact.loc[0, 'mean']) / promo_impact.loc[0, 'mean'] * 100
            fig.suptitle(f'Promotion Impact Analysis (Lift: {lift:.1f}%)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
        return fig
    
    def create_interactive_dashboard(self, df: pd.DataFrame) -> go.Figure:
        """
        Create interactive dashboard using Plotly
        """
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Sales Time Series', 'Sales Distribution',
                          'Weekly Pattern', 'Monthly Pattern',
                          'Promotion Impact', 'Forecast'),
            specs=[[{"type": "scatter"}, {"type": "box"}],
                   [{"type": "bar"}, {"type": "bar"}],
                   [{"type": "box"}, {"type": "scatter"}]]
        )
        
        # Sales time series
        fig.add_trace(
            go.Scatter(x=df['date'], y=df['sales_quantity'],
                      mode='lines', name='Sales',
                      line=dict(color='blue', width=1)),
            row=1, col=1
        )
        
        # Sales distribution
        fig.add_trace(
            go.Box(y=df['sales_quantity'], name='Sales Distribution'),
            row=1, col=2
        )
        
        # Weekly pattern
        weekly_avg = df.groupby('day_of_week')['sales_quantity'].mean()
        fig.add_trace(
            go.Bar(x=['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'],
                  y=weekly_avg, name='Weekly Pattern'),
            row=2, col=1
        )
        
        # Monthly pattern
        monthly_avg = df.groupby('month')['sales_quantity'].mean()
        fig.add_trace(
            go.Bar(x=list(range(1, 13)), y=monthly_avg, name='Monthly Pattern'),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(height=900, title_text="SuperFresh Sales Analytics Dashboard",
                         showlegend=True)
        fig.update_xaxes(title_text="Date", row=1, col=1)
        fig.update_yaxes(title_text="Sales Quantity", row=1, col=1)
        
        return fig
    
    def generate_performance_report(self, metrics: dict, model_name: str) -> str:
        """
        Generate HTML report with model performance metrics
        """
        html_template = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>SuperFresh Model Performance Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .container {{ max-width: 800px; margin: auto; }}
                .metric {{ background-color: #f0f0f0; padding: 20px; margin: 10px; border-radius: 5px; }}
                .metric-value {{ font-size: 24px; font-weight: bold; color: #2c3e50; }}
                .good {{ color: green; }}
                .average {{ color: orange; }}
                .poor {{ color: red; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>SuperFresh Model Performance Report</h1>
                <h2>Model: {model_name}</h2>
                <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                
                <div class="metric">
                    <h3>MAE (Mean Absolute Error)</h3>
                    <div class="metric-value">{metrics.get('MAE', 'N/A'):.2f}</div>
                    <p>Average prediction error in units</p>
                </div>
                
                <div class="metric">
                    <h3>RMSE (Root Mean Square Error)</h3>
                    <div class="metric-value">{metrics.get('RMSE', 'N/A'):.2f}</div>
                    <p>Standard deviation of prediction errors</p>
                </div>
                
                <div class="metric">
                    <h3>R² Score</h3>
                    <div class="metric-value {self._get_r2_class(metrics.get('R2', 0))}">
                        {metrics.get('R2', 'N/A'):.3f}
                    </div>
                    <p>Proportion of variance explained by the model</p>
                </div>
                
                <div class="metric">
                    <h3>MAPE</h3>
                    <div class="metric-value">{metrics.get('MAPE', 'N/A'):.2f}%</div>
                    <p>Mean Absolute Percentage Error</p>
                </div>
            </div>
        </body>
        </html>
        """
        return html_template
    
    def _get_r2_class(self, r2: float) -> str:
        """Return CSS class based on R² value"""
        if r2 >= 0.8:
            return "good"
        elif r2 >= 0.6:
            return "average"
        else:
            return "poor"