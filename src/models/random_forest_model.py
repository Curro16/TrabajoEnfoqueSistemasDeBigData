"""
Random Forest Model Implementation for Sales Forecasting
"""

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
import logging
from datetime import datetime
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RandomForestForecaster:
    """
    Random Forest model for sales forecasting with feature engineering
    and hyperparameter optimization
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize Random Forest model
        
        Args:
            config: Dictionary with model parameters
        """
        self.config = config or {}
        self.model = None
        self.scaler = StandardScaler()
        self.feature_importance_ = None
        
        logger.info("RandomForestForecaster initialized")
    
    def prepare_features(self, df: pd.DataFrame, target_col: str = 'sales_quantity',
                         exclude_cols: Optional[list] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features for Random Forest model
        
        Args:
            df: Input DataFrame
            target_col: Target column name
            exclude_cols: Columns to exclude from features
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        logger.info("Preparing features for Random Forest")
        
        if exclude_cols is None:
            exclude_cols = ['date', target_col, 'ds', 'y', 'ingestion_timestamp']
        
        # Select features (exclude non-numeric and target)
        feature_cols = [col for col in df.columns 
                       if col not in exclude_cols 
                       and df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
        
        # Handle categorical variables if any
        categorical_cols = [col for col in df.columns 
                          if col not in exclude_cols 
                          and col not in feature_cols]
        
        for cat_col in categorical_cols:
            # Create dummy variables for categorical columns
            dummies = pd.get_dummies(df[cat_col], prefix=cat_col)
            df = pd.concat([df, dummies], axis=1)
            feature_cols.extend(dummies.columns.tolist())
        
        X = df[feature_cols].copy()
        y = df[target_col].copy()
        
        # Handle missing values
        X = X.fillna(0)
        y = y.fillna(0)
        
        logger.info(f"Prepared {X.shape[1]} features for training")
        return X, y
    
    def hyperparameter_tuning(self, X_train: pd.DataFrame, y_train: pd.Series,
                             cv_folds: int = 5, n_iter: int = 20) -> Dict:
        """
        Perform hyperparameter tuning using RandomizedSearchCV with time series cross validation
        
        Args:
            X_train: Training features
            y_train: Training target
            cv_folds: Number of cross-validation folds
            n_iter: Number of parameter combinations to try
            
        Returns:
            Best parameters dictionary
        """
        logger.info("Starting hyperparameter tuning for Random Forest")
        
        # Parameter grid
        param_grid = {
            'n_estimators': [50, 100, 200, 300, 500],
            'max_depth': [5, 10, 15, 20, 30, None],
            'min_samples_split': [2, 5, 10, 20],
            'min_samples_leaf': [1, 2, 4, 8],
            'max_features': ['sqrt', 'log2', None, 0.5, 0.7],
            'bootstrap': [True, False]
        }
        
        # Time series cross validation
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        # Initialize Random Forest
        rf = RandomForestRegressor(random_state=42, n_jobs=-1)
        
        # Randomized search
        random_search = RandomizedSearchCV(
            rf, param_grid, n_iter=n_iter, cv=tscv,
            scoring='neg_root_mean_squared_error',
            random_state=42, n_jobs=-1, verbose=1
        )
        
        # Fit
        random_search.fit(X_train, y_train)
        
        best_params = random_search.best_params_
        best_score = -random_search.best_score_
        
        logger.info(f"Best parameters: {best_params} (RMSE: {best_score:.2f})")
        
        # Update config with best parameters
        self.config.update(best_params)
        
        return best_params
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              tune_hyperparams: bool = True) -> 'RandomForestForecaster':
        """
        Train Random Forest model
        
        Args:
            X_train: Training features
            y_train: Training target
            tune_hyperparams: Whether to perform hyperparameter tuning
            
        Returns:
            Trained model instance
        """
        logger.info("Training Random Forest model")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Hyperparameter tuning
        if tune_hyperparams:
            best_params = self.hyperparameter_tuning(X_train_scaled, y_train)
        else:
            best_params = {
                'n_estimators': self.config.get('n_estimators', 100),
                'max_depth': self.config.get('max_depth', 10),
                'min_samples_split': self.config.get('min_samples_split', 5),
                'min_samples_leaf': self.config.get('min_samples_leaf', 2),
                'max_features': self.config.get('max_features', 'sqrt'),
                'bootstrap': self.config.get('bootstrap', True)
            }
        
        # Initialize model with best parameters
        self.model = RandomForestRegressor(
            n_estimators=best_params['n_estimators'],
            max_depth=best_params['max_depth'],
            min_samples_split=best_params['min_samples_split'],
            min_samples_leaf=best_params['min_samples_leaf'],
            max_features=best_params['max_features'],
            bootstrap=best_params['bootstrap'],
            random_state=42,
            n_jobs=-1
        )
        
        # Train
        self.model.fit(X_train_scaled, y_train)
        
        # Store feature importance
        self.feature_importance_ = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info(f"Random Forest model trained with {self.model.n_estimators} trees")
        logger.info(f"Top 5 features:\n{self.feature_importance_.head(5)}")
        
        return self
    
    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions
        
        Args:
            X_test: Test features
            
        Returns:
            Array of predictions
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Scale features
        X_test_scaled = self.scaler.transform(X_test)
        
        # Generate predictions
        predictions = self.model.predict(X_test_scaled)
        
        logger.info(f"Generated {len(predictions)} predictions")
        return predictions
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info("Evaluating Random Forest model")
        
        # Generate predictions
        y_pred = self.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Calculate MAPE (avoid division by zero)
        mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100
        
        metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape
        }
        
        logger.info(f"Evaluation metrics: {metrics}")
        return metrics
    
    def save_model(self, path: str):
        """Save model and scaler to disk"""
        if self.model is None:
            raise ValueError("No model to save")
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'config': self.config,
            'feature_importance': self.feature_importance_
        }
        joblib.dump(model_data, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model and scaler from disk"""
        model_data = joblib.load(path)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.config = model_data['config']
        self.feature_importance_ = model_data.get('feature_importance')
        logger.info(f"Model loaded from {path}")