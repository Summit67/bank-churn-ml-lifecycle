import pandas as pd
import hashlib
from pathlib import Path

archive = Path("churn-source.zip")
if hashlib.sha256(archive.read_bytes()).hexdigest() != "44f808d595284c2b0aeaf62e1aa63293b4145882c0998753aebdedd073a8bb01":
    raise ValueError("Archive differs from Kaggle v1")
Path("data").mkdir(exist_ok=True)

# Загружаем датасет
df = pd.read_csv('churn-source.zip', compression='zip')

# Дроп ненужных колонок
df = df.drop(columns=['RowNumber', 'CustomerId', 'Surname'])

# Распределение классов в датасете
print(df['Exited'].value_counts())

# Сохраняем подготовленные данные в новый CSV файл
df.to_csv('data/churn.csv', index=False, lineterminator='\r\n')
