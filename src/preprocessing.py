import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self, df):
        self.df = df.copy()
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def handle_missing_values(self):
        """Handle missing values in the dataset"""
        print("Handling missing values...")
        
        # Numerical columns - impute with median
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0:
            for col in num_cols:
                if self.df[col].isnull().any():
                    median_val = self.df[col].median()
                    self.df[col] = self.df[col].fillna(median_val)
                    print(f"  Filled {col} with median: {median_val:.2f}")
        
        # Categorical columns - impute with mode
        cat_cols = self.df.select_dtypes(include=['object']).columns
        for col in cat_cols:
            if self.df[col].isnull().any():
                mode_val = self.df[col].mode()[0] if not self.df[col].mode().empty else 'Unknown'
                self.df[col] = self.df[col].fillna(mode_val)
                print(f"  Filled {col} with mode: {mode_val}")
        
        return self
    
    def remove_duplicates(self):
        """Remove duplicate rows"""
        print("Removing duplicates...")
        initial_count = len(self.df)
        self.df = self.df.drop_duplicates()
        removed = initial_count - len(self.df)
        if removed > 0:
            print(f"Removed {removed} duplicate rows")
        return self
    
    def encode_categorical(self, columns=None):
        """Encode categorical variables - FIXED VERSION"""
        print("Encoding categorical variables...")
        
        if columns is None:
            # Only encode non-ID categorical columns
            cat_cols = self.df.select_dtypes(include=['object']).columns
            columns = [col for col in cat_cols if col not in ['ID', 'Locality']]
        
        for col in columns:
            if col in self.df.columns:
                print(f"  Encoding {col}...")
                le = LabelEncoder()
                
                # Handle NaN values first
                self.df[col] = self.df[col].fillna('Unknown')
                
                # Convert to string and encode
                try:
                    self.df[col] = le.fit_transform(self.df[col].astype(str))
                    self.label_encoders[col] = le
                    print(f"    Unique values: {len(le.classes_)}")
                except Exception as e:
                    print(f"    Error encoding {col}: {e}")
                    # If encoding fails, drop the column
                    self.df = self.df.drop(columns=[col])
        
        return self
    
    def scale_numerical(self, columns=None):
        """Scale numerical features - OPTIONAL, NOT RECOMMENDED for tree-based models"""
        print("Scaling numerical features...")
        
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns
            # Don't scale ID and target variables
            exclude = ['ID', 'Good_Investment', 'Future_Price_5Y', 'Investment_Score']
            columns = [col for col in columns if col not in exclude]
        
        if len(columns) > 0:
            # Only scale if there are features to scale
            self.df[columns] = self.scaler.fit_transform(self.df[columns])
        
        return self
    
    def create_target_variables(self):
        """Create target variables for classification and regression - SIMPLIFIED VERSION"""
        print("Creating target variables...")
        
        # REGRESSION TARGET: Future price after 5 years (8% annual appreciation)
        appreciation_rate = 0.08
        years = 5
        self.df['Future_Price_5Y'] = self.df['Price_in_Lakhs'] * ((1 + appreciation_rate) ** years)
        
        # Calculate Price per Sq Ft if not exists
        if 'Price_per_SqFt' not in self.df.columns and 'Size_in_SqFt' in self.df.columns:
            self.df['Price_per_SqFt'] = self.df['Price_in_Lakhs'] * 100000 / self.df['Size_in_SqFt']
        
        # SIMPLIFIED CLASSIFICATION TARGET: Good Investment
        # Strategy: Properties below median price are good investments
        median_price = self.df['Price_in_Lakhs'].median()
        self.df['Good_Investment'] = (self.df['Price_in_Lakhs'] <= median_price).astype(int)
        
        # Create simple investment score (0-3)
        self.df['Investment_Score'] = 0
        
        # Score based on BHK
        if 'BHK' in self.df.columns:
            self.df.loc[self.df['BHK'] >= 3, 'Investment_Score'] += 1
        
        # Score based on age (newer is better)
        if 'Age_of_Property' in self.df.columns:
            self.df.loc[self.df['Age_of_Property'] <= 5, 'Investment_Score'] += 1
        
        # Score based on price per sq ft (lower is better)
        if 'Price_per_SqFt' in self.df.columns:
            median_pps = self.df['Price_per_SqFt'].median()
            self.df.loc[self.df['Price_per_SqFt'] <= median_pps, 'Investment_Score'] += 1
        
        print(f"Good Investments: {self.df['Good_Investment'].sum()} ({self.df['Good_Investment'].mean()*100:.1f}%)")
        print(f"Average Investment Score: {self.df['Investment_Score'].mean():.2f}")
        
        return self
    
    def get_processed_data(self):
        """Return processed dataframe"""
        print(f"\nProcessed data shape: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")
        return self.df