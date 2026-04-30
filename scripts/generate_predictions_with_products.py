"""
Generar predicciones por producto - Para Power BI
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

print("Generando predicciones por producto...")

# Cargar datos históricos
sales = pd.read_csv('data/sample_data/sales_history.csv')
sales['date'] = pd.to_datetime(sales['date'])

# Obtener productos únicos
products = sales['product_id'].unique()
print(f"Productos encontrados: {len(products)}")

# Generar predicciones por producto
all_predictions = []
last_date = sales['date'].max()

for product_id in products[:10]:  # Top 10 productos para no saturar
    # Filtrar ventas de este producto
    product_sales = sales[sales['product_id'] == product_id]
    avg_sales = product_sales['sales_quantity'].mean()
    
    for i in range(1, 31):  # 30 días
        pred_date = last_date + timedelta(days=i)
        day_of_week = pred_date.weekday()
        is_weekend = 1 if day_of_week >= 5 else 0
        
        # Estacionalidad
        month = pred_date.month
        if month in [11, 12]:
            seasonal = 1.4
        elif month in [6, 7, 8]:
            seasonal = 1.2
        else:
            seasonal = 1.0
        
        predicted = avg_sales * (1 + is_weekend * 0.3) * seasonal
        predicted = max(0, predicted + np.random.normal(0, predicted * 0.1))
        
        all_predictions.append({
            'product_id': product_id,
            'date': pred_date.strftime('%Y-%m-%d'),
            'predicted_sales': round(predicted, 2),
            'lower_bound': round(predicted * 0.85, 2),
            'upper_bound': round(predicted * 1.15, 2)
        })

# Guardar
predictions_df = pd.DataFrame(all_predictions)
predictions_df.to_csv('predictions_by_product.csv', index=False)

print(f"✅ Generadas {len(predictions_df)} predicciones para {len(products[:10])} productos")
print("📁 Guardado en: predictions_by_product.csv")

# También actualizar recommendations para incluir más info
recommendations = pd.read_csv('recommendations.csv')

# Agregar nombre de producto ficticio para mejor visualización
product_names = {
    1: "Producto Estrella A",
    2: "Producto Premium B", 
    3: "Producto Básico C",
    4: "Producto Estacional D",
    5: "Producto Económico E",
    6: "Producto Gourmet F",
    7: "Producto Familiar G",
    8: "Producto Infantil H",
    9: "Producto Lujo I",
    10: "Producto Diario J"
}

recommendations['product_name'] = recommendations['product_id'].map(product_names)
recommendations.to_csv('recommendations_enhanced.csv', index=False)

print("✅ Recommendations mejoradas guardadas en: recommendations_enhanced.csv")
print("\n🎯 Ahora importa en Power BI:")
print("   - predictions_by_product.csv")
print("   - recommendations_enhanced.csv")