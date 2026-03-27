import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                           roc_auc_score, mean_squared_error, mean_absolute_error, r2_score)
import numpy as np
import pandas as pd
import pickle
import os

class ModelTrainer:
    def __init__(self, df, test_size=0.2, random_state=42):
        self.df = df
        self.test_size = test_size
        self.random_state = random_state
        self.models = {}
        self.metrics = {}
        self.label_encoders = {}
        
        # Set up MLflow
        mlflow.set_tracking_uri("sqlite:///mlruns.db")
        mlflow.set_experiment("real-estate-investment")
    
    def prepare_data(self):
        """Prepare data for modeling - FIXED VERSION WITH PROPER NaN HANDLING"""
        print("Preparing data for modeling...")
        
        # Ensure target columns exist
        if 'Good_Investment' not in self.df.columns:
            # Create binary target based on median price
            median_price = self.df['Price_in_Lakhs'].median()
            self.df['Good_Investment'] = (self.df['Price_in_Lakhs'] <= median_price).astype(int)
        
        if 'Future_Price_5Y' not in self.df.columns:
            # Create future price (8% annual appreciation for 5 years)
            self.df['Future_Price_5Y'] = self.df['Price_in_Lakhs'] * (1.08 ** 5)
        
        # Features to exclude
        exclude_cols = ['ID', 'Good_Investment', 'Future_Price_5Y', 
                       'Price_in_Lakhs', 'Investment_Score']
        
        # Remove exclude_cols that don't exist in dataframe
        exclude_cols = [col for col in exclude_cols if col in self.df.columns]
        
        # Select features
        X = self.df.drop(columns=exclude_cols)
        
        print(f"Initial features: {X.shape[1]}")
        
        # **FIRST: Handle missing values in original data**
        print("\nHandling missing values...")
        
        # Handle numerical columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if X[col].isnull().any():
                median_val = X[col].median()
                X[col] = X[col].fillna(median_val)
                print(f"  Filled NaN in {col} with median: {median_val:.2f}")
        
        # Identify categorical columns
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        
        print(f"\nFound {len(categorical_cols)} categorical columns: {categorical_cols}")
        
        # Label encode categorical columns for XGBoost compatibility
        X_encoded = X.copy()
        self.label_encoders = {}
        
        for col in categorical_cols:
            print(f"  Encoding: {col} (Unique values: {X[col].nunique()})")
            
            # Handle missing values first
            X_encoded[col] = X_encoded[col].fillna('Unknown')
            
            # Convert to string and encode
            X_encoded[col] = X_encoded[col].astype(str)
            try:
                le = LabelEncoder()
                X_encoded[col] = le.fit_transform(X_encoded[col])
                self.label_encoders[col] = le
            except Exception as e:
                print(f"    Warning: Could not encode {col}: {e}")
                print(f"    Dropping column {col}")
                X_encoded = X_encoded.drop(columns=[col])
        
        # **CRITICAL: Convert ALL columns to numeric and handle NaN**
        print("\nConverting all columns to numeric...")
        
        for col in X_encoded.columns:
            # Convert to numeric, coercing errors to NaN
            X_encoded[col] = pd.to_numeric(X_encoded[col], errors='coerce')
        
        # **FILL ALL REMAINING NaN VALUES**
        print("Filling remaining NaN values...")
        
        # Fill numeric columns with median
        numeric_cols = X_encoded.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if X_encoded[col].isnull().any():
                median_val = X_encoded[col].median()
                X_encoded[col] = X_encoded[col].fillna(median_val)
                print(f"  Filled NaN in {col} with median: {median_val:.2f}")
        
        # Final NaN check
        nan_count = X_encoded.isnull().sum().sum()
        if nan_count > 0:
            print(f"\nWARNING: Still found {nan_count} NaN values after filling.")
            print("Filling remaining NaN with 0...")
            X_encoded = X_encoded.fillna(0)
        
        print(f"\n✅ NaN check passed! Total NaN values: {X_encoded.isnull().sum().sum()}")
        
        # Targets
        y_class = self.df['Good_Investment']
        y_reg = self.df['Future_Price_5Y']
        
        # Split data
        try:
            X_train, X_test, y_train_class, y_test_class, y_train_reg, y_test_reg = train_test_split(
                X_encoded, y_class, y_reg, test_size=self.test_size, 
                random_state=self.random_state, stratify=y_class
            )
        except:
            # If stratification fails
            X_train, X_test, y_train_class, y_test_class, y_train_reg, y_test_reg = train_test_split(
                X_encoded, y_class, y_reg, test_size=self.test_size, 
                random_state=self.random_state
            )
        
        print(f"\nTraining data: {X_train.shape[0]} samples, {X_train.shape[1]} features")
        print(f"Test data: {X_test.shape[0]} samples")
        print(f"Good investments in train: {y_train_class.mean():.2%}")
        print(f"Good investments in test: {y_test_class.mean():.2%}")
        
        # Final verification
        print(f"\nFinal NaN check:")
        print(f"  X_train NaN: {X_train.isnull().sum().sum()}")
        print(f"  X_test NaN: {X_test.isnull().sum().sum()}")
        
        return X_train, X_test, y_train_class, y_test_class, y_train_reg, y_test_reg
    
    def train_classification_model(self, X_train, X_test, y_train, y_test):
        """Train and evaluate classification models - FIXED for XGBoost"""
        print("\n" + "="*60)
        print("Training Classification Models")
        print("="*60)
        
        # **CRITICAL: Final NaN check and fill**
        print("Final data preparation for classification...")
        X_train = X_train.fillna(X_train.median())
        X_test = X_test.fillna(X_train.median())  # Use training median for test
        
        # Ensure data is float for XGBoost
        X_train = X_train.astype(float)
        X_test = X_test.astype(float)
        
        print(f"Data types in X_train: {X_train.dtypes.unique()}")
        print(f"NaN in X_train after prep: {X_train.isnull().sum().sum()}")
        print(f"NaN in X_test after prep: {X_test.isnull().sum().sum()}")
        
        # Define models - USING MODELS THAT HANDLE MISSING VALUES BETTER
        models = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'xgboost': XGBClassifier(
                n_estimators=100, 
                random_state=42, 
                use_label_encoder=False, 
                eval_metric='logloss',
                verbosity=0
            ),
            # Logistic regression needs extra care with NaN
            'logistic_regression': LogisticRegression(max_iter=1000, random_state=42)
        }
        
        best_model = None
        best_score = 0
        classification_results = []
        
        for model_name, model in models.items():
            print(f"\nTraining {model_name}...")
            
            with mlflow.start_run(run_name=f"classification_{model_name}"):
                try:
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
                    
                    # Calculate metrics
                    accuracy = accuracy_score(y_test, y_pred)
                    precision = precision_score(y_test, y_pred, zero_division=0)
                    recall = recall_score(y_test, y_pred, zero_division=0)
                    f1 = f1_score(y_test, y_pred, zero_division=0)
                    roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0
                    
                    # Cross-validation
                    cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='accuracy')  # Reduced cv for speed
                    cv_mean = cv_scores.mean()
                    cv_std = cv_scores.std()
                    
                    # Log parameters
                    mlflow.log_param("model_type", model_name)
                    mlflow.log_param("n_features", X_train.shape[1])
                    
                    # Log metrics
                    mlflow.log_metric("accuracy", accuracy)
                    mlflow.log_metric("precision", precision)
                    mlflow.log_metric("recall", recall)
                    mlflow.log_metric("f1_score", f1)
                    mlflow.log_metric("roc_auc", roc_auc)
                    mlflow.log_metric("cv_mean", cv_mean)
                    mlflow.log_metric("cv_std", cv_std)
                    
                    # Log model
                    mlflow.sklearn.log_model(model, f"model_{model_name}")
                    
                    # Store results
                    result = {
                        'Model': model_name,
                        'Accuracy': accuracy,
                        'Precision': precision,
                        'Recall': recall,
                        'F1-Score': f1,
                        'ROC-AUC': roc_auc,
                        'CV Mean': cv_mean,
                        'CV Std': cv_std
                    }
                    classification_results.append(result)
                    
                    print(f"  Accuracy: {accuracy:.4f}")
                    print(f"  Precision: {precision:.4f}")
                    print(f"  Recall: {recall:.4f}")
                    print(f"  F1-Score: {f1:.4f}")
                    print(f"  ROC-AUC: {roc_auc:.4f}")
                    
                    # Save best model
                    if accuracy > best_score:
                        best_score = accuracy
                        best_model = model
                        
                except Exception as e:
                    print(f"  ❌ Error training {model_name}: {str(e)[:100]}...")
                    # Skip this model if it fails
                    continue
        
        # Create results dataframe
        if classification_results:
            class_results_df = pd.DataFrame(classification_results)
            class_results_df = class_results_df.sort_values('Accuracy', ascending=False)
            
            print("\nClassification Results Summary:")
            print("="*60)
            print(class_results_df.to_string(index=False))
            
            self.models['classification'] = best_model
            self.metrics['classification'] = class_results_df
        else:
            print("\n❌ All classification models failed!")
            self.models['classification'] = None
        
        return best_model
    
    def train_regression_model(self, X_train, X_test, y_train, y_test):
        """Train and evaluate regression models - FIXED for XGBoost"""
        print("\n" + "="*60)
        print("Training Regression Models")
        print("="*60)
        
        # **CRITICAL: Final NaN check and fill**
        print("Final data preparation for regression...")
        X_train = X_train.fillna(X_train.median())
        X_test = X_test.fillna(X_train.median())  # Use training median for test
        
        # Ensure data is float for XGBoost
        X_train = X_train.astype(float)
        X_test = X_test.astype(float)
        
        print(f"Data types in X_train: {X_train.dtypes.unique()}")
        print(f"NaN in X_train after prep: {X_train.isnull().sum().sum()}")
        print(f"NaN in X_test after prep: {X_test.isnull().sum().sum()}")
        
        # Define models
        models = {
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'xgboost': XGBRegressor(
                n_estimators=100, 
                random_state=42,
                verbosity=0
            ),
            'linear_regression': LinearRegression()
        }
        
        best_model = None
        best_rmse = float('inf')
        regression_results = []
        
        for model_name, model in models.items():
            print(f"\nTraining {model_name}...")
            
            with mlflow.start_run(run_name=f"regression_{model_name}"):
                try:
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred = model.predict(X_test)
                    
                    # Calculate metrics
                    mse = mean_squared_error(y_test, y_pred)
                    rmse = np.sqrt(mse)
                    mae = mean_absolute_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    
                    # Percentage errors
                    y_test_nonzero = np.where(y_test == 0, 1, y_test)
                    mape = np.mean(np.abs((y_test - y_pred) / y_test_nonzero)) * 100
                    
                    # Cross-validation
                    cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='r2')  # Reduced cv for speed
                    cv_mean = cv_scores.mean()
                    cv_std = cv_scores.std()
                    
                    # Log parameters
                    mlflow.log_param("model_type", model_name)
                    
                    # Log metrics
                    mlflow.log_metric("mse", mse)
                    mlflow.log_metric("rmse", rmse)
                    mlflow.log_metric("mae", mae)
                    mlflow.log_metric("r2", r2)
                    mlflow.log_metric("mape", mape)
                    mlflow.log_metric("cv_mean", cv_mean)
                    mlflow.log_metric("cv_std", cv_std)
                    
                    # Log model
                    mlflow.sklearn.log_model(model, f"model_{model_name}")
                    
                    # Store results
                    result = {
                        'Model': model_name,
                        'RMSE': rmse,
                        'MAE': mae,
                        'R2': r2,
                        'MAPE': mape,
                        'CV R2 Mean': cv_mean,
                        'CV R2 Std': cv_std
                    }
                    regression_results.append(result)
                    
                    print(f"  RMSE: {rmse:.2f}")
                    print(f"  MAE: {mae:.2f}")
                    print(f"  R² Score: {r2:.4f}")
                    print(f"  MAPE: {mape:.2f}%")
                    
                    # Save best model
                    if rmse < best_rmse:
                        best_rmse = rmse
                        best_model = model
                        
                except Exception as e:
                    print(f"  ❌ Error training {model_name}: {str(e)[:100]}...")
                    # Skip this model if it fails
                    continue
        
        # Create results dataframe
        if regression_results:
            reg_results_df = pd.DataFrame(regression_results)
            reg_results_df = reg_results_df.sort_values('R2', ascending=False)
            
            print("\nRegression Results Summary:")
            print("="*60)
            print(reg_results_df.to_string(index=False))
            
            self.models['regression'] = best_model
            self.metrics['regression'] = reg_results_df
        else:
            print("\n❌ All regression models failed!")
            self.models['regression'] = None
        
        return best_model
    
    def save_models(self, X_train):
        """Save trained models and metadata"""
        print("\nSaving models...")
        
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
        
        # Save classification model
        if 'classification' in self.models and self.models['classification'] is not None:
            with open('models/best_classification_model.pkl', 'wb') as f:
                pickle.dump(self.models['classification'], f)
            print("✓ Classification model saved")
        else:
            print("⚠️ No classification model to save")
        
        # Save regression model
        if 'regression' in self.models and self.models['regression'] is not None:
            with open('models/best_regression_model.pkl', 'wb') as f:
                pickle.dump(self.models['regression'], f)
            print("✓ Regression model saved")
        else:
            print("⚠️ No regression model to save")
        
        # Save feature columns
        if X_train is not None:
            with open('models/feature_columns.pkl', 'wb') as f:
                pickle.dump(X_train.columns.tolist(), f)
            print("✓ Feature columns saved")
        
        # Save label encoders
        if self.label_encoders:
            with open('models/label_encoders.pkl', 'wb') as f:
                pickle.dump(self.label_encoders, f)
            print(f"✓ {len(self.label_encoders)} label encoders saved")
        
        # Save metrics
        os.makedirs('reports', exist_ok=True)
        if 'classification' in self.metrics and self.metrics['classification'] is not None:
            self.metrics['classification'].to_csv('reports/classification_metrics.csv', index=False)
            print("✓ Classification metrics saved")
        
        if 'regression' in self.metrics and self.metrics['regression'] is not None:
            self.metrics['regression'].to_csv('reports/regression_metrics.csv', index=False)
            print("✓ Regression metrics saved")
        
        print("\nAll models saved successfully!")