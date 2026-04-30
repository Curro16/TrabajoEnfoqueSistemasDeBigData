"""
Subida a AWS S3 - Usando variables de entorno
"""

import os
import boto3
from botocore.exceptions import NoCredentialsError, ClientError
from datetime import datetime

print("=" * 60)
print("SUBIDA A AWS S3 - SUPERFRESH")
print("=" * 60)

# Configuración - Usa variables de entorno por seguridad
# Para configurar: $env:AWS_ACCESS_KEY_ID="tu_key"
#                $env:AWS_SECRET_ACCESS_KEY="tu_secret"
#                $env:AWS_DEFAULT_REGION="us-east-1"

BUCKET_NAME = "superfresh-forecast-data"

# Verificar credenciales
print("\n1. Verificando credenciales AWS...")
try:
    session = boto3.Session()
    credentials = session.get_credentials()
    if credentials:
        print("   ✅ Credenciales encontradas")
    else:
        print("   ⚠️ No se encontraron credenciales")
        print("\n🔧 Configura tus credenciales:")
        print("   Windows PowerShell:")
        print('   $env:AWS_ACCESS_KEY_ID="TU_ACCESS_KEY"')
        print('   $env:AWS_SECRET_ACCESS_KEY="TU_SECRET_KEY"')
        print('   $env:AWS_DEFAULT_REGION="us-east-1"')
        exit()
except Exception as e:
    print(f"   ❌ Error: {e}")
    exit()

# Crear cliente S3
s3_client = boto3.client('s3')

# Crear bucket si no existe
print("\n2. Verificando bucket...")
try:
    s3_client.head_bucket(Bucket=BUCKET_NAME)
    print(f"   ✅ Bucket '{BUCKET_NAME}' ya existe")
except:
    try:
        s3_client.create_bucket(Bucket=BUCKET_NAME)
        print(f"   ✅ Bucket '{BUCKET_NAME}' creado")
    except Exception as e:
        print(f"   ⚠️ No se pudo crear bucket: {e}")

# Archivos a subir
files_to_upload = [
    'predictions_by_product.csv',
    'recommendations_enhanced.csv',
    'model_comparison.csv',
    'multi_source_evidence.txt'
]

print("\n3. Subiendo archivos...")
successful = []
failed = []

for file in files_to_upload:
    if os.path.exists(file):
        try:
            s3_client.upload_file(
                file, 
                BUCKET_NAME, 
                f"superfresh_data/{datetime.now().strftime('%Y%m%d')}/{file}"
            )
            print(f"   ✅ Subido: {file}")
            successful.append(file)
        except Exception as e:
            print(f"   ❌ Error subiendo {file}: {e}")
            failed.append(file)
    else:
        print(f"   ⚠️ Archivo no encontrado: {file}")
        failed.append(file)

# Subir modelo también
if os.path.exists('models/random_forest_model.pkl'):
    try:
        s3_client.upload_file(
            'models/random_forest_model.pkl',
            BUCKET_NAME,
            f"superfresh_data/models/random_forest_model.pkl"
        )
        print(f"   ✅ Subido: random_forest_model.pkl")
        successful.append('random_forest_model.pkl')
    except Exception as e:
        print(f"   ❌ Error subiendo modelo: {e}")

# Resumen
print("\n" + "=" * 60)
print("📊 RESUMEN SUBIDA S3")
print("=" * 60)
print(f"   ✅ Subidos: {len(successful)} archivos")
print(f"   ❌ Fallidos: {len(failed)} archivos")
print(f"   📁 Bucket: {BUCKET_NAME}")
print(f"   📂 Ruta: superfresh_data/{datetime.now().strftime('%Y%m%d')}/")

# Generar URL de consola
print(f"\n🔗 Para ver en AWS Console:")
print(f"   https://s3.console.aws.amazon.com/s3/buckets/{BUCKET_NAME}")

# Guardar evidencia
with open('s3_upload_evidence.txt', 'w', encoding='utf-8') as f:
    f.write("AWS S3 UPLOAD EVIDENCE\n")
    f.write("=" * 40 + "\n\n")
    f.write(f"Fecha: {datetime.now()}\n")
    f.write(f"Bucket: {BUCKET_NAME}\n\n")
    f.write("Archivos subidos:\n")
    for file in successful:
        f.write(f"  - {file}\n")
    if failed:
        f.write("\nArchivos fallidos:\n")
        for file in failed:
            f.write(f"  - {file}\n")

print("\n📁 Evidencia guardada: s3_upload_evidence.txt")