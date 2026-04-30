"""
SuperFresh Pipeline - Sin Prophet (solo Random Forest)
Ejecuta este archivo en lugar de scripts/run_pipeline.py
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
import os
warnings.filterwarnings('ignore')

print("=" * 60)
print("SUPERFRESH FORECASTING PIPELINE (SIN PROPHET)")
print("=" * 60)

# Crear directorios necesarios
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 1. Cargar datos
print("\n📂 PASO 1: Cargando datos...")
sales = pd.read_csv('data/sample_data/sales_history.csv')
promotions = pd.read_csv('data/sample_data/promotions.csv')
weather = pd.read_csv('data/sample_data/weather_data.csv')

sales['date'] = pd.to_datetime(sales['date'])
promotions['start_date'] = pd.to_datetime(promotions['start_date'])
promotions['end_date'] = pd.to_datetime(promotions['end_date'])
weather['date'] = pd.to_datetime(weather['date'])

print(f"   ✅ Ventas: {len(sales):,} registros")
print(f"   ✅ Promociones: {len(promotions):,} registros")
print(f"   ✅ Clima: {len(weather):,} registros")

# 2. Feature Engineering simplificado
print("\n🔧 PASO 2: Ingeniería de features...")

# Agregar features temporales
sales['day_of_week'] = sales['date'].dt.dayofweek
sales['month'] = sales['date'].dt.month
sales['is_weekend'] = (sales['day_of_week'] >= 5).astype(int)

# Unir con promociones
sales['has_promotion'] = 0
for idx, row in promotions.iterrows():
    mask = (sales['product_id'] == row['product_id']) & \
           (sales['date'] >= row['start_date']) & \
           (sales['date'] <= row['end_date'])
    sales.loc[mask, 'has_promotion'] = 1
    sales.loc[mask, 'discount_percent'] = row['discount_percent']

sales['discount_percent'] = sales['discount_percent'].fillna(0)

# Unir con clima
sales = sales.merge(weather[['store_id', 'date', 'temperature', 'precipitation']], 
                    on=['store_id', 'date'], how='left')
sales['temperature'] = sales['temperature'].fillna(sales['temperature'].mean())
sales['precipitation'] = sales['precipitation'].fillna(0)

print(f"   ✅ Features creadas: {len(sales.columns)} columnas")

# 3. Entrenar modelo Random Forest
print("\n🤖 PASO 3: Entrenando modelo Random Forest...")

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Preparar features para un producto específico (para simplificar)
product_id = sales['product_id'].iloc[0]
product_data = sales[sales['product_id'] == product_id].copy()

feature_cols = ['day_of_week', 'month', 'is_weekend', 'has_promotion', 
                'discount_percent', 'temperature', 'precipitation']
target_col = 'sales_quantity'

# Eliminar filas con valores nulos
product_data = product_data.dropna(subset=feature_cols + [target_col])

X = product_data[feature_cols]
y = product_data[target_col]

# Dividir datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entrenar modelo
rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# Predecir
y_pred = rf.predict(X_test)

# Calcular métricas
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"   ✅ Modelo entrenado")
print(f"   📊 MAE: {mae:.2f}")
print(f"   📊 RMSE: {rmse:.2f}")
print(f"   📊 R²: {r2:.3f}")

# 4. Guardar modelo
print("\n💾 PASO 4: Guardando modelo...")
import joblib
joblib.dump(rf, 'models/random_forest_model.pkl')
print("   ✅ Modelo guardado en 'models/random_forest_model.pkl'")

# 5. Generar predicciones futuras
print("\n🔮 PASO 5: Generando predicciones futuras...")

from datetime import timedelta

last_date = sales['date'].max()
future_predictions = []

for i in range(1, 31):
    future_date = last_date + timedelta(days=i)
    
    # Crear features para la fecha futura
    future_features = pd.DataFrame([{
        'day_of_week': future_date.weekday(),
        'month': future_date.month,
        'is_weekend': 1 if future_date.weekday() >= 5 else 0,
        'has_promotion': 0,  # Asumir sin promoción por defecto
        'discount_percent': 0,
        'temperature': 20,  # Temperatura promedio
        'precipitation': 5
    }])
    
    pred = rf.predict(future_features)[0]
    
    future_predictions.append({
        'date': future_date.strftime('%Y-%m-%d'),
        'predicted_sales': round(max(0, pred), 2),
        'lower_bound': round(max(0, pred * 0.85), 2),
        'upper_bound': round(pred * 1.15, 2)
    })

pred_df = pd.DataFrame(future_predictions)
pred_df.to_csv('predictions.csv', index=False)
print(f"   ✅ Predicciones para 30 días guardadas en 'predictions.csv'")

# 6. Generar recomendaciones de stock
print("\n📦 PASO 6: Generando recomendaciones de inventario...")

recommendations = []
for product in sales['product_id'].unique()[:10]:  # Top 10 productos
    prod_data = sales[sales['product_id'] == product]
    avg_daily = prod_data['sales_quantity'].mean()
    
    # Simular stock actual
    current_stock = np.random.randint(50, 500)
    
    lead_time = 7
    safety_days = 3
    
    reorder_point = avg_daily * lead_time
    safety_stock = avg_daily * safety_days
    recommended_order = max(0, int(reorder_point + safety_stock - current_stock + avg_daily * 7))
    
    days_until_out = current_stock / max(avg_daily, 1)
    
    if days_until_out <= lead_time:
        risk = "CRÍTICO"
        color = "🔴"
    elif days_until_out <= lead_time * 1.5:
        risk = "ALTO"
        color = "🟠"
    else:
        risk = "NORMAL"
        color = "🟢"
    
    recommendations.append({
        'product_id': product,
        'avg_daily_sales': round(avg_daily, 1),
        'current_stock': current_stock,
        'reorder_point': int(reorder_point),
        'recommended_order': recommended_order,
        'days_until_out': int(days_until_out),
        'risk_level': risk,
        'alert': color
    })

rec_df = pd.DataFrame(recommendations)
rec_df.to_csv('recommendations.csv', index=False)
print(f"   ✅ Recomendaciones guardadas en 'recommendations.csv'")

# 7. Mostrar resumen
print("\n" + "=" * 60)
print("📊 RESUMEN DE RESULTADOS")
print("=" * 60)

print("\n🎯 PRODUCTOS CON RIESGO CRÍTICO:")
critical = rec_df[rec_df['risk_level'] == 'CRÍTICO']
if len(critical) > 0:
    print(critical[['product_id', 'days_until_out', 'recommended_order']].to_string(index=False))
else:
    print("   ✅ No hay productos con riesgo crítico")

print("\n📈 MÉTRICAS DEL MODELO:")
print(f"   Error Medio Absoluto (MAE): {mae:.2f}")
print(f"   Raíz del Error Cuadrático Medio (RMSE): {rmse:.2f}")
print(f"   Coeficiente de Determinación (R²): {r2:.3f}")

print("\n🔮 PREDICCIONES PRÓXIMOS 7 DÍAS:")
for pred in future_predictions[:7]:
    print(f"   {pred['date']}: {pred['predicted_sales']:.0f} unidades")

print("\n" + "=" * 60)
print("✅ PIPELINE COMPLETADO CON ÉXITO")
print("=" * 60)
print("\n📁 ARCHIVOS GENERADOS:")
print("   - models/random_forest_model.pkl")
print("   - predictions.csv")
print("   - recommendations.csv")
print("\n🚀 Para iniciar la API, ejecuta: uvicorn src.api.main:app --reload")