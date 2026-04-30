"""
Subir datos a MySQL - SuperFresh (VERSIÓN CORREGIDA)
Requiere XAMPP con MySQL corriendo
"""

import pandas as pd
import mysql.connector
from mysql.connector import Error
import os

print("=" * 60)
print("SUBIR DATOS A MYSQL - SUPERFRESH")
print("=" * 60)

# Configuración XAMPP (por defecto)
config = {
    'host': 'localhost',
    'user': 'root',
    'password': '',  # XAMPP por defecto no tiene contraseña
    'database': 'superfresh_db'
}

# 1. Verificar archivos
print("\n1. Verificando archivos...")
files_needed = ['model_comparison.csv', 'predictions_by_product.csv', 'recommendations_enhanced.csv']
for f in files_needed:
    if os.path.exists(f):
        print(f"   ✅ {f}")
    else:
        print(f"   ❌ {f} NO ENCONTRADO")
        exit()

# Ver nombres de columnas
print("\n   Columnas en recommendations_enhanced.csv:")
df_test = pd.read_csv('recommendations_enhanced.csv')
print(f"   {df_test.columns.tolist()}")

# 2. Conectar a MySQL
print("\n2. Conectando a MySQL...")
try:
    conn = mysql.connector.connect(**config)
    cursor = conn.cursor()
    print("   ✅ Conectado a MySQL")
    
    # Crear base de datos si no existe
    cursor.execute("CREATE DATABASE IF NOT EXISTS superfresh_db")
    cursor.execute("USE superfresh_db")
    print("   ✅ Base de datos lista")
    
except Error as e:
    print(f"   ❌ Error: {e}")
    print("\n⚠️ Asegúrate de que XAMPP está corriendo:")
    print("   1. Abre XAMPP Control Panel")
    print("   2. Haz clic en 'Start' en MySQL")
    print("   3. Ejecuta este script nuevamente")
    exit()

# 3. Crear tablas
print("\n3. Creando tablas...")

cursor.execute("DROP TABLE IF EXISTS model_comparison")
cursor.execute("""
    CREATE TABLE model_comparison (
        id INT AUTO_INCREMENT PRIMARY KEY,
        model_name VARCHAR(50),
        mae FLOAT,
        rmse FLOAT,
        r2 FLOAT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
""")

cursor.execute("DROP TABLE IF EXISTS sales_predictions")
cursor.execute("""
    CREATE TABLE sales_predictions (
        id INT AUTO_INCREMENT PRIMARY KEY,
        product_id INT,
        date DATE,
        predicted_sales FLOAT,
        lower_bound FLOAT,
        upper_bound FLOAT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
""")

cursor.execute("DROP TABLE IF EXISTS stock_recommendations")
cursor.execute("""
    CREATE TABLE stock_recommendations (
        id INT AUTO_INCREMENT PRIMARY KEY,
        product_id INT,
        product_name VARCHAR(100),
        current_stock INT,
        recommended_order INT,
        days_until_out INT,
        risk_level VARCHAR(20),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
""")

print("   ✅ Tablas creadas")

# 4. Subir comparativa de modelos
print("\n4. Subiendo comparativa de modelos...")
comparison = pd.read_csv('model_comparison.csv')
for _, row in comparison.iterrows():
    sql = "INSERT INTO model_comparison (model_name, mae, rmse, r2) VALUES (%s, %s, %s, %s)"
    values = (row['Modelo'], float(row['MAE']), float(row['RMSE']), float(row['R²']))
    cursor.execute(sql, values)
conn.commit()
print(f"   ✅ {len(comparison)} registros insertados")

# 5. Subir predicciones
print("\n5. Subiendo predicciones...")
predictions = pd.read_csv('predictions_by_product.csv')
for _, row in predictions.iterrows():
    sql = """INSERT INTO sales_predictions 
             (product_id, date, predicted_sales, lower_bound, upper_bound)
             VALUES (%s, %s, %s, %s, %s)"""
    values = (int(row['product_id']), row['date'], 
              float(row['predicted_sales']), float(row['lower_bound']), float(row['upper_bound']))
    cursor.execute(sql, values)
conn.commit()
print(f"   ✅ {len(predictions)} registros insertados")

# 6. Subir recomendaciones (VERSIÓN CORREGIDA - detecta nombres)
print("\n6. Subiendo recomendaciones...")
recommendations = pd.read_csv('recommendations_enhanced.csv')

# Ver nombres reales de columnas
cols = recommendations.columns.tolist()
print(f"   Columnas detectadas: {cols}")

# Mapear nombres según lo que exista
if 'recommended_order_quantity' in cols:
    order_col = 'recommended_order_quantity'
elif 'recommended_order' in cols:
    order_col = 'recommended_order'
else:
    order_col = cols[[c for c in cols if 'order' in c.lower()][0]] if any('order' in c.lower() for c in cols) else None

if 'days_until_out_of_stock' in cols:
    days_col = 'days_until_out_of_stock'
elif 'days_until_out' in cols:
    days_col = 'days_until_out'
else:
    days_col = cols[[c for c in cols if 'day' in c.lower()][0]] if any('day' in c.lower() for c in cols) else None

print(f"   Usando columna de pedido: {order_col}")
print(f"   Usando columna de días: {days_col}")

for _, row in recommendations.iterrows():
    sql = """INSERT INTO stock_recommendations 
             (product_id, product_name, current_stock, recommended_order, days_until_out, risk_level)
             VALUES (%s, %s, %s, %s, %s, %s)"""
    
    product_id = int(row['product_id'])
    product_name = str(row['product_name']) if 'product_name' in cols else f"Producto {product_id}"
    current_stock = int(row['current_stock']) if 'current_stock' in cols else 0
    recommended_order = int(row[order_col]) if order_col else 0
    days_until_out = int(row[days_col]) if days_col else 0
    risk_level = str(row['risk_level']) if 'risk_level' in cols else 'UNKNOWN'
    
    values = (product_id, product_name, current_stock, recommended_order, days_until_out, risk_level)
    cursor.execute(sql, values)

conn.commit()
print(f"   ✅ {len(recommendations)} registros insertados")

# 7. Verificar
print("\n7. Verificando...")
cursor.execute("SELECT COUNT(*) FROM model_comparison")
count = cursor.fetchone()[0]
print(f"   📊 model_comparison: {count} registros")

cursor.execute("SELECT COUNT(*) FROM sales_predictions")
count = cursor.fetchone()[0]
print(f"   📊 sales_predictions: {count} registros")

cursor.execute("SELECT COUNT(*) FROM stock_recommendations")
count = cursor.fetchone()[0]
print(f"   📊 stock_recommendations: {count} registros")

# 8. Mostrar ejemplo
print("\n8. Ejemplo de datos en MySQL:")
cursor.execute("SELECT product_id, product_name, current_stock, recommended_order, risk_level FROM stock_recommendations WHERE risk_level = 'CRITICAL' LIMIT 3")
results = cursor.fetchall()
for row in results:
    print(f"   Producto {row[0]} ({row[1]}): Stock={row[2]}, Pedido={row[3]}, Riesgo={row[4]}")

cursor.close()
conn.close()

print("\n" + "=" * 60)
print("✅ DATOS SUBIDOS A MYSQL CORRECTAMENTE")
print("=" * 60)
print("\n📁 Para verificar: http://localhost/phpmyadmin")
print("   Base de datos: superfresh_db")
print("   Usuario: root")
print("   Contraseña: (dejar vacío)")