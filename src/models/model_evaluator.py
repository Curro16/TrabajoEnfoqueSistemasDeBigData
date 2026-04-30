"""
Model Evaluator Module
Provides comprehensive model comparison and evaluation metrics
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation and comparison
    - Multiple metrics calculation
    - Cross-validation support
    - Model comparison reports
    - Statistical significance testing
    """
    
    def __init__(self):
        logger.info("ModelEvaluator initialized")
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive set of evaluation metrics
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['MAE'] = mean_absolute_error(y_true, y_pred)
        metrics['RMSE'] = np.sqrt(mean_squared_error(y_true, y_pred))
        metrics['MSE'] = mean_squared_error(y_true, y_pred)
        metrics['R2'] = r2_score(y_true, y_pred)
        
        # MAPE (avoid division by zero)
        y_true_nonzero = np.where(y_true == 0, 1e-8, y_true)
        metrics['MAPE'] = np.mean(np.abs((y_true - y_pred) / y_true_nonzero)) * 100
        
        # SMAPE (Symmetric Mean Absolute Percentage Error)
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        denominator = np.where(denominator == 0, 1e-8, denominator)
        metrics['SMAPE'] = np.mean(100 * np.abs(y_pred - y_true) / denominator)
        
        # Additional metrics
        metrics['MDA'] = self._mean_directional_accuracy(y_true, y_pred)
        metrics['MaxError'] = np.max(np.abs(y_true - y_pred))
        metrics['MedAE'] = np.median(np.abs(y_true - y_pred))
        
        return metrics
    
    def _mean_directional_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Directional Accuracy (direction of change prediction)
        """
        if len(y_true) < 2:
            return 0.0
        
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        
        if len(true_direction) == 0:
            return 0.0
        
        correct = true_direction == pred_direction
        return np.mean(correct) * 100
    
    def compare_models(self, 
                      model_predictions: Dict[str, np.ndarray],
                      y_true: np.ndarray,
                      sort_by: str = 'RMSE') -> pd.DataFrame:
        """
        Compare multiple models and return sorted comparison DataFrame
        
        Args:
            model_predictions: Dictionary mapping model names to predictions
            y_true: Actual values
            sort_by: Metric to sort by
            
        Returns:
            DataFrame with comparison results
        """
        results = []
        
        for model_name, y_pred in model_predictions.items():
            metrics = self.calculate_metrics(y_true, y_pred)
            metrics['Model'] = model_name
            results.append(metrics)
        
        df_results = pd.DataFrame(results)
        
        # Set Model as first column
        cols = ['Model'] + [c for c in df_results.columns if c != 'Model']
        df_results = df_results[cols]
        
        # Sort by specified metric
        df_results = df_results.sort_values(sort_by, ascending=False if sort_by == 'R2' else True)
        
        logger.info(f"Model comparison completed. Best model by {sort_by}: {df_results.iloc[0]['Model']}")
        return df_results
    
    def cross_validate(self, model, X: pd.DataFrame, y: pd.Series, 
                      cv_folds: int = 5, scoring: str = 'rmse') -> Dict[str, float]:
        """
        Perform time series cross-validation
        
        Args:
            model: Model instance with fit and predict methods
            X: Features
            y: Target
            cv_folds: Number of cross-validation folds
            scoring: Scoring metric ('rmse', 'mae', 'r2')
            
        Returns:
            Dictionary with cross-validation metrics
        """
        from sklearn.model_selection import TimeSeriesSplit
        
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        scores = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            model_clone = model.__class__(**model.get_params() if hasattr(model, 'get_params') else {})
            model_clone.fit(X_train, y_train)
            y_pred = model_clone.predict(X_val)
            
            if scoring == 'rmse':
                score = np.sqrt(mean_squared_error(y_val, y_pred))
            elif scoring == 'mae':
                score = mean_absolute_error(y_val, y_pred)
            elif scoring == 'r2':
                score = r2_score(y_val, y_pred)
            else:
                score = mean_squared_error(y_val, y_pred)
            
            scores.append(score)
            logger.info(f"Fold {fold + 1}/{cv_folds}: {scoring} = {score:.4f}")
        
        results = {
            f'mean_{scoring}': np.mean(scores),
            f'std_{scoring}': np.std(scores),
            f'min_{scoring}': np.min(scores),
            f'max_{scoring}': np.max(scores),
            'scores': scores
        }
        
        logger.info(f"Cross-validation completed: {scoring} = {results[f'mean_{scoring}']:.4f} (+/- {results[f'std_{scoring}']:.4f})")
        return results
    
    def evaluate_forecast_accuracy(self, forecasts: List[Dict], actuals: pd.Series) -> pd.DataFrame:
        """
        Evaluate forecast accuracy over different horizons
        
        Args:
            forecasts: List of forecast dictionaries with 'horizon' and 'predictions'
            actuals: Actual values
            
        Returns:
            DataFrame with accuracy by horizon
        """
        results = []
        
        for forecast in forecasts:
            horizon = forecast['horizon']
            y_pred = np.array(forecast['predictions'][:horizon])
            y_true = actuals.values[:horizon]
            
            metrics = self.calculate_metrics(y_true, y_pred)
            metrics['horizon'] = horizon
            results.append(metrics)
        
        df_results = pd.DataFrame(results)
        logger.info(f"Evaluated forecast accuracy for {len(forecasts)} horizons")
        return df_results
    
    def generate_report(self, metrics: Dict[str, float], model_name: str) -> str:
        """
        Generate formatted report of model performance
        
        Args:
            metrics: Dictionary of metrics
            model_name: Name of the model
            
        Returns:
            Formatted report string
        """
        report = f"""
{'='*60}
MODEL PERFORMANCE REPORT: {model_name}
{'='*60}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

METRICS SUMMARY:
{'─'*40}
  Mean Absolute Error (MAE):     {metrics.get('MAE', 0):.4f}
  Root Mean Square Error (RMSE): {metrics.get('RMSE', 0):.4f}
  Mean Squared Error (MSE):      {metrics.get('MSE', 0):.4f}
  R² Score:                      {metrics.get('R2', 0):.4f}
  Mean Absolute % Error (MAPE):  {metrics.get('MAPE', 0):.2f}%
  Symmetric MAPE (SMAPE):        {metrics.get('SMAPE', 0):.2f}%
  Mean Directional Accuracy:     {metrics.get('MDA', 0):.2f}%
  Max Error:                     {metrics.get('MaxError', 0):.2f}
  Median Absolute Error:         {metrics.get('MedAE', 0):.4f}

INTERPRETATION:
{'─'*40}
  R² Score: {'Excellent' if metrics.get('R2', 0) > 0.9 else 
            'Good' if metrics.get('R2', 0) > 0.8 else 
            'Fair' if metrics.get('R2', 0) > 0.7 else 'Poor'}
  MAPE: {'Excellent (<5%)' if metrics.get('MAPE', 100) < 5 else
        'Good (5-10%)' if metrics.get('MAPE', 100) < 10 else
        'Fair (10-20%)' if metrics.get('MAPE', 100) < 20 else
        'Poor (>20%)'}
{'='*60}
"""
        return report
    
    def statistical_significance_test(self, errors_model1: np.ndarray, 
                                      errors_model2: np.ndarray) -> Dict[str, float]:
        """
        Perform statistical significance test between two models
        
        Args:
            errors_model1: Errors from first model
            errors_model2: Errors from second model
            
        Returns:
            Dictionary with test results
        """
        from scipy import stats
        
        # Paired t-test
        t_stat, p_value = stats.ttest_rel(errors_model1, errors_model2)
        
        # Wilcoxon signed-rank test (non-parametric)
        w_stat, w_p_value = stats.wilcoxon(errors_model1, errors_model2)
        
        # Cohen's d effect size
        diff = errors_model1 - errors_model2
        pooled_std = np.sqrt((np.var(errors_model1) + np.var(errors_model2)) / 2)
        cohens_d = np.mean(diff) / pooled_std if pooled_std > 0 else 0
        
        results = {
            't_statistic': t_stat,
            't_p_value': p_value,
            'wilcoxon_statistic': w_stat,
            'wilcoxon_p_value': w_p_value,
            'cohens_d': cohens_d,
            'significant_at_95': p_value < 0.05
        }
        
        logger.info(f"Statistical test: p-value = {p_value:.6f}, {'Significant' if results['significant_at_95'] else 'Not significant'}")
        return results