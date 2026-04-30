"""
Modelo de Regresión Lineal - Segundo modelo para comparación
VERSIÓN CORREGIDA
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("MODELO DE REGRESIÓN LINEAL - SUPERFRESH")
print("=" * 60)

# 1. Cargar datos
print("\n1. Cargando datos...")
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

# 2. Feature Engineering (versión simplificada y robusta)
print("\n2. Creando features...")

# Features temporales
sales['day_of_week'] = sales['date'].dt.dayofweek
sales['month'] = sales['date'].dt.month
sales['is_weekend'] = (sales['day_of_week'] >= 5).astype(int)

# Inicializar columnas de promociones (como float para evitar problemas)
sales['has_promotion'] = 0
sales['discount_percent'] = 0.0

# Agregar promociones (manera más segura)
print("   Procesando promociones...")
for idx, row in promotions.iterrows():
    # Filtro por producto y fechas
    mask = (sales['product_id'] == row['product_id']) & \
           (sales['date'] >= row['start_date']) & \
           (sales['date'] <= row['end_date'])
    
    # Usar .loc con valores convertidos correctamente
    sales.loc[mask, 'has_promotion'] = 1
    sales.loc[mask, 'discount_percent'] = float(row['discount_percent'])

print(f"   {sales['has_promotion'].sum():,} registros con promoción")

# Agregar clima
print("   Procesando clima...")
sales = sales.merge(weather[['store_id', 'date', 'temperature', 'precipitation']], 
                    on=['store_id', 'date'], how='left')
sales['temperature'] = sales['temperature'].fillna(20)
sales['precipitation'] = sales['precipitation'].fillna(0)

print(f"   ✅ Features creadas: {len(sales.columns)} columnas")

# 3. Verificar tipos de datos
print("\n3. Verificando tipos de datos...")
print(f"   discount_percent tipo: {sales['discount_percent'].dtype}")
print(f"   has_promotion tipo: {sales['has_promotion'].dtype}")

# 4. Preparar datos (tomamos producto 1 como ejemplo)
print("\n4. Preparando datos para modelo...")
product_data = sales[sales['product_id'] == 1].copy()
product_data = product_data.dropna()

features = ['day_of_week', 'month', 'is_weekend', 'has_promotion', 
            'temperature', 'precipitation']
X = product_data[features].astype(float)  # Forzar a float
y = product_data['sales_quantity'].astype(float)

print(f"   Muestras: {len(X)}")
print(f"   Features: {features}")

# Dividir
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"   ✅ Train: {len(X_train)} registros, Test: {len(X_test)} registros")

# 5. Entrenar Regresión Lineal
print("\n5. Entrenando Regresión Lineal...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# 6. Predicciones y métricas
y_pred_lr = lr_model.predict(X_test)

mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)

print(f"\n   📊 REGRESIÓN LINEAL:")
print(f"   MAE: {mae_lr:.2f}")
print(f"   RMSE: {rmse_lr:.2f}")
print(f"   R²: {r2_lr:.4f}")

# 7. Random Forest para comparación
print("\n6. Entrenando Random Forest para comparación...")
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)

print(f"\n   📊 RANDOM FOREST:")
print(f"   MAE: {mae_rf:.2f}")
print(f"   RMSE: {rmse_rf:.2f}")
print(f"   R²: {r2_rf:.4f}")

# 8. Tabla comparativa
print("\n" + "=" * 60)
print("📊 TABLA COMPARATIVA DE MODELOS")
print("=" * 60)

comparativa = pd.DataFrame({
    'Modelo': ['Regresión Lineal', 'Random Forest'],
    'MAE': [round(mae_lr, 2), round(mae_rf, 2)],
    'RMSE': [round(rmse_lr, 2), round(rmse_rf, 2)],
    'R²': [round(r2_lr, 4), round(r2_rf, 4)]
})

print(comparativa.to_string(index=False))

print("\n" + "=" * 60)
print("✅ CONCLUSIÓN:")
print("=" * 60)

if r2_rf > r2_lr:
    mejora_r2 = ((r2_rf - r2_lr) / abs(r2_lr)) * 100 if r2_lr != 0 else 100
    print(f"✅ Random Forest es el modelo recomendado para SuperFresh")
    print(f"   - Mejora R²: +{r2_rf - r2_lr:.4f} ({mejora_r2:.1f}%)")
    print(f"   - Reduce MAE en {mae_lr - mae_rf:.2f} unidades")
    print(f"   - Reduce RMSE en {rmse_lr - rmse_rf:.2f} unidades")
else:
    print("✅ Regresión Lineal es suficiente para este caso")

# 9. Feature Importance de Random Forest
print("\n7. Importancia de features (Random Forest):")
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importancia': rf_model.feature_importances_
}).sort_values('Importancia', ascending=False)

for _, row in feature_importance.iterrows():
    print(f"   {row['Feature']}: {row['Importancia']:.4f}")

# 10. Guardar resultados
comparativa.to_csv('model_comparison.csv', index=False)
print("\n📁 Resultados guardados en: model_comparison.csv")

print("\n" + "=" * 60)
print("✅ EJECUCIÓN COMPLETADA")
print("=" * 60)