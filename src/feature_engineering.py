import pandas as pd
import numpy as np

class FeatureEngineer:
    def __init__(self, df):
        self.df = df.copy()
    
    def create_basic_features(self):
        """Create basic derived features - FIXED VERSION"""
        print("Creating basic features...")
        
        # Price per BHK (handle division by zero)
        if 'BHK' in self.df.columns and 'Price_in_Lakhs' in self.df.columns:
            self.df['Price_per_BHK'] = self.df['Price_in_Lakhs'] / self.df['BHK'].replace(0, 1)
        
        # Size per BHK
        if 'BHK' in self.df.columns and 'Size_in_SqFt' in self.df.columns:
            self.df['SqFt_per_BHK'] = self.df['Size_in_SqFt'] / self.df['BHK'].replace(0, 1)
        
        # Floor ratio (handle division by zero)
        if 'Floor_No' in self.df.columns and 'Total_Floors' in self.df.columns:
            self.df['Floor_Ratio'] = (self.df['Floor_No'] + 1) / (self.df['Total_Floors'] + 1)
        
        # Property age categories
        if 'Age_of_Property' in self.df.columns:
            bins = [0, 5, 10, 20, 50, 100]
            labels = ['New', 'Recent', 'Mid_Age', 'Old', 'Heritage']
            self.df['Age_Category'] = pd.cut(self.df['Age_of_Property'], 
                                           bins=bins, labels=labels, right=False)
            # Convert to numerical for modeling
            self.df['Age_Category_Encoded'] = pd.Categorical(self.df['Age_Category']).codes
        
        return self
    
    def create_location_features(self):
        """Create location-based features - SIMPLIFIED VERSION"""
        print("Creating location features...")
        
        if 'City' in self.df.columns:
            try:
                # City-wise median price
                city_median = self.df.groupby('City')['Price_in_Lakhs'].median()
                self.df['City_Median_Price'] = self.df['City'].map(city_median)
                
                # Price relative to city median
                self.df['Price_to_City_Median'] = self.df['Price_in_Lakhs'] / self.df['City_Median_Price']
                
                # City-level price per sq ft
                if 'Price_per_SqFt' in self.df.columns:
                    city_avg_pps = self.df.groupby('City')['Price_per_SqFt'].mean()
                    self.df['City_Avg_PPS'] = self.df['City'].map(city_avg_pps)
                    self.df['PPS_to_City_Avg'] = self.df['Price_per_SqFt'] / self.df['City_Avg_PPS']
            except:
                print("  Warning: Could not create all location features")
        
        return self
    
    def create_amenity_scores(self):
        """Create amenity scores - FIXED VERSION"""
        print("Creating amenity scores...")
        
        # School score (1-5 based on quantiles)
        if 'Nearby_Schools' in self.df.columns:
            try:
                if self.df['Nearby_Schools'].nunique() >= 5:
                    self.df['School_Score'] = pd.qcut(self.df['Nearby_Schools'], 
                                                    q=5, labels=[1, 2, 3, 4, 5], duplicates='drop')
                    self.df['School_Score'] = self.df['School_Score'].astype(float)
                else:
                    # If not enough unique values, use linear scaling
                    max_val = self.df['Nearby_Schools'].max()
                    self.df['School_Score'] = (self.df['Nearby_Schools'] / max_val * 5).clip(1, 5)
            except:
                self.df['School_Score'] = 3  # Default value
        
        # Hospital score
        if 'Nearby_Hospitals' in self.df.columns:
            try:
                if self.df['Nearby_Hospitals'].nunique() >= 5:
                    self.df['Hospital_Score'] = pd.qcut(self.df['Nearby_Hospitals'], 
                                                      q=5, labels=[1, 2, 3, 4, 5], duplicates='drop')
                    self.df['Hospital_Score'] = self.df['Hospital_Score'].astype(float)
                else:
                    max_val = self.df['Nearby_Hospitals'].max()
                    self.df['Hospital_Score'] = (self.df['Nearby_Hospitals'] / max_val * 5).clip(1, 5)
            except:
                self.df['Hospital_Score'] = 3
        
        # Transport score (assuming it's numerical or categorical)
        if 'Public_Transport_Accessibility' in self.df.columns:
            try:
                # Check if it's categorical text
                if self.df['Public_Transport_Accessibility'].dtype == 'object':
                    # Map text to scores
                    transport_map = {'Low': 1, 'Medium': 3, 'High': 5}
                    self.df['Transport_Score'] = self.df['Public_Transport_Accessibility'].map(transport_map)
                else:
                    # It's numerical
                    if self.df['Public_Transport_Accessibility'].nunique() >= 5:
                        self.df['Transport_Score'] = pd.qcut(self.df['Public_Transport_Accessibility'], 
                                                           q=5, labels=[1, 2, 3, 4, 5], duplicates='drop')
                        self.df['Transport_Score'] = self.df['Transport_Score'].astype(float)
                    else:
                        max_val = self.df['Public_Transport_Accessibility'].max()
                        self.df['Transport_Score'] = (self.df['Public_Transport_Accessibility'] / max_val * 5).clip(1, 5)
            except:
                self.df['Transport_Score'] = 3
        
        # Create overall infrastructure score
        infrastructure_cols = []
        for col in ['School_Score', 'Hospital_Score', 'Transport_Score']:
            if col in self.df.columns:
                infrastructure_cols.append(col)
        
        if infrastructure_cols:
            self.df['Infrastructure_Score'] = self.df[infrastructure_cols].mean(axis=1)
        
        return self
    
    def create_investment_features(self):
        """Create investment-specific features - SIMPLIFIED VERSION"""
        print("Creating investment features...")
        
        # Growth potential score
        self.df['Growth_Score'] = 0
        
        # Score based on city growth potential (simplified)
        if 'City' in self.df.columns:
            # All major cities get a point
            major_cities = ['Bangalore', 'Pune', 'Hyderabad', 'Chennai', 'Mumbai', 'Delhi', 
                           'Gurgaon', 'Noida', 'Ahmedabad', 'Kolkata']
            self.df['High_Growth_City'] = self.df['City'].astype(str).isin(major_cities).astype(int)
            self.df['Growth_Score'] += self.df['High_Growth_City']
        
        # Property age score (newer is better)
        if 'Age_of_Property' in self.df.columns:
            self.df.loc[self.df['Age_of_Property'] <= 5, 'Growth_Score'] += 2
            self.df.loc[(self.df['Age_of_Property'] > 5) & (self.df['Age_of_Property'] <= 10), 'Growth_Score'] += 1
        
        # Size score
        if 'Size_in_SqFt' in self.df.columns:
            self.df.loc[self.df['Size_in_SqFt'] >= 1000, 'Growth_Score'] += 1
            self.df.loc[self.df['Size_in_SqFt'] >= 1500, 'Growth_Score'] += 1
        
        # BHK score
        if 'BHK' in self.df.columns:
            self.df.loc[self.df['BHK'] >= 3, 'Growth_Score'] += 1
        
        # Rental yield estimate (3% annual rental yield assumption)
        self.df['Estimated_Monthly_Rental'] = self.df['Price_in_Lakhs'] * 100000 * 0.003
        self.df['Annual_Rental_Yield_Pct'] = (self.df['Estimated_Monthly_Rental'] * 12) / (self.df['Price_in_Lakhs'] * 100000) * 100
        
        # Combined investment score
        investment_features = ['Growth_Score']
        if 'Infrastructure_Score' in self.df.columns:
            investment_features.append('Infrastructure_Score')
        
        if 'Price_to_City_Median' in self.df.columns:
            # Lower price relative to city median is better
            self.df['Price_Appreciation_Score'] = 0
            self.df.loc[self.df['Price_to_City_Median'] < 0.9, 'Price_Appreciation_Score'] = 2
            self.df.loc[(self.df['Price_to_City_Median'] >= 0.9) & (self.df['Price_to_City_Median'] <= 1.1), 'Price_Appreciation_Score'] = 1
            investment_features.append('Price_Appreciation_Score')
        
        if len(investment_features) > 0:
            self.df['Combined_Investment_Score'] = self.df[investment_features].sum(axis=1)
        
        return self
    
    def handle_missing_new_features(self):
        """Handle missing values in new features - FIXED VERSION"""
        print("Handling missing values in new features...")
        
        # Identify new features created by this class
        new_features = [col for col in self.df.columns 
                       if col not in ['ID', 'Price_in_Lakhs', 'Size_in_SqFt', 'BHK', 
                                     'Year_Built', 'Age_of_Property', 'Good_Investment',
                                     'Future_Price_5Y', 'City', 'Property_Type']]
        
        for col in new_features:
            if self.df[col].isnull().any():
                if self.df[col].dtype in ['float64', 'int64']:
                    # Fill with median for numerical
                    median_val = self.df[col].median()
                    self.df[col] = self.df[col].fillna(median_val)
                elif self.df[col].dtype == 'object':
                    # Fill with mode for categorical
                    mode_val = self.df[col].mode()[0] if not self.df[col].mode().empty else 'Unknown'
                    self.df[col] = self.df[col].fillna(mode_val)
                elif self.df[col].dtype.name == 'category':
                    # For categorical dtype
                    self.df[col] = self.df[col].fillna(self.df[col].mode()[0] if not self.df[col].mode().empty else 'Unknown')
        
        return self
    
    def get_engineered_data(self):
        """Return engineered dataframe"""
        print(f"\nEngineered data shape: {self.df.shape}")
        print(f"New columns added: {[col for col in self.df.columns if col.endswith('_Score') or '_per_' in col or '_to_' in col]}")
        return self.df