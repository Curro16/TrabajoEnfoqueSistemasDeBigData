#!/usr/bin/env python3
"""
Generate sample data for SuperFresh forecasting system
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

# Create directories
os.makedirs("data/sample_data", exist_ok=True)

# Parameters
start_date = datetime(2022, 1, 1)
end_date = datetime(2024, 12, 31)
num_stores = 5
num_products = 20

date_range = pd.date_range(start_date, end_date, freq='D')

print("Generating sample data for SuperFresh...")

# 1. Generate sales history
sales_data = []
for store_id in range(1, num_stores + 1):
    for product_id in range(1, num_products + 1):
        base_demand = np.random.normal(100, 30)
        
        for date in date_range:
            # Add seasonality
            month = date.month
            day_of_week = date.weekday()
            
            # Monthly seasonality (higher in summer for some products, winter for others)
            if product_id % 3 == 0:  # Summer products
                seasonal_factor = 1 + 0.5 * np.sin(2 * np.pi * (month - 6) / 12)
            elif product_id % 3 == 1:  # Winter products
                seasonal_factor = 1 + 0.5 * np.sin(2 * np.pi * (month - 12) / 12)
            else:  # Year-round products
                seasonal_factor = 1
            
            # Weekly pattern (higher on weekends)
            weekend_factor = 1.5 if day_of_week >= 5 else 1
            
            # Random noise
            noise = np.random.normal(1, 0.15)
            
            # Calculate sales
            sales = base_demand * seasonal_factor * weekend_factor * noise
            sales = max(0, int(sales))
            
            # Price (inverse relationship with demand)
            price = 10 + product_id * 0.5 + np.random.normal(0, 2)
            if sales > base_demand * 1.2:
                price = price * 0.9  # Lower price for high demand
            
            total_revenue = sales * price
            customer_count = int(sales / np.random.uniform(1.5, 3))
            
            sales_data.append({
                'store_id': store_id,
                'product_id': product_id,
                'date': date,
                'sales_quantity': sales,
                'unit_price': round(price, 2),
                'total_sales': round(total_revenue, 2),
                'customer_count': customer_count
            })

sales_df = pd.DataFrame(sales_data)
sales_df.to_csv('data/sample_data/sales_history.csv', index=False)
print(f"Sales data generated: {len(sales_df):,} records")

# 2. Generate promotions
promotions = []
promotion_types = ['Discount', 'BOGO', 'Bundle', 'Flash Sale', 'Loyalty Points']
promotion_id = 1

for store_id in range(1, num_stores + 1):
    for product_id in range(1, num_products + 1):
        # Each product gets 5-10 promotions per year
        num_promotions = np.random.randint(5, 11) * 3  # Over 3 years
        
        for _ in range(num_promotions):
            start_date_promo = start_date + timedelta(days=random.randint(0, (end_date - start_date).days - 7))
            duration = random.randint(3, 14)
            end_date_promo = start_date_promo + timedelta(days=duration)
            
            promotions.append({
                'store_id': store_id,
                'product_id': product_id,
                'promotion_id': promotion_id,
                'start_date': start_date_promo,
                'end_date': end_date_promo,
                'discount_percent': round(random.uniform(5, 40), 1),
                'promotion_type': random.choice(promotion_types)
            })
            promotion_id += 1

promotions_df = pd.DataFrame(promotions)
promotions_df.to_csv('data/sample_data/promotions.csv', index=False)
print(f"Promotions generated: {len(promotions_df):,} records")

# 3. Generate weather data
weather_conditions = ['Sunny', 'Cloudy', 'Rainy', 'Snowy', 'Stormy']
weather_data = []

for store_id in range(1, num_stores + 1):
    for date in date_range:
        month = date.month
        # Temperature by season
        if month in [12, 1, 2]:
            temp = np.random.normal(5, 5)
        elif month in [3, 4, 5]:
            temp = np.random.normal(15, 7)
        elif month in [6, 7, 8]:
            temp = np.random.normal(25, 8)
        else:
            temp = np.random.normal(15, 6)
        
        precipitation = max(0, np.random.exponential(5))
        humidity = np.random.normal(60, 20)
        humidity = max(0, min(100, humidity))
        
        weather_data.append({
            'store_id': store_id,
            'date': date,
            'temperature': round(temp, 1),
            'precipitation': round(precipitation, 1),
            'humidity': round(humidity, 1),
            'weather_condition': np.random.choice(weather_conditions, p=[0.5, 0.2, 0.15, 0.1, 0.05])
        })

weather_df = pd.DataFrame(weather_data)
weather_df.to_csv('data/sample_data/weather_data.csv', index=False)
print(f"Weather data generated: {len(weather_df):,} records")

# 4. Generate holidays
holidays = [
    ('2022-01-01', 'New Year\'s Day', True, False),
    ('2022-12-25', 'Christmas Day', True, False),
    ('2022-12-31', 'New Year\'s Eve', False, True),
    ('2023-01-01', 'New Year\'s Day', True, False),
    ('2023-12-25', 'Christmas Day', True, False),
    ('2024-01-01', 'New Year\'s Day', True, False),
    ('2024-12-25', 'Christmas Day', True, False),
]

# Add variable holidays (simplified)
for year in [2022, 2023, 2024]:
    holidays.append((f'{year}-11-24', 'Black Friday', False, True))
    holidays.append((f'{year}-11-25', 'Cyber Monday', False, True))

holidays_df = pd.DataFrame(holidays, columns=['date', 'holiday_name', 'is_national_holiday', 'is_regional_holiday'])
holidays_df.to_csv('data/sample_data/holidays.csv', index=False)
print(f"Holidays generated: {len(holidays_df)} records")

print("\nSample data generation complete!")
print("Files saved to: data/sample_data/")