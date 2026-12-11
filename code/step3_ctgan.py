import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from ctgan import CTGAN
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

print("=" * 60)
print("گام ۳: متعادل‌سازی داده‌ها با CTGAN (نسخه نهایی)")
print("=" * 60)

# ۱. بارگذاری داده خام و پیش‌پردازش
df = pd.read_excel('churn_retail.xlsx', sheet_name='E Comm')
df = df.drop(columns=['CustomerID'])

# درون‌یابی
for col in df.select_dtypes(include=[np.number]).columns:
    if col != 'Churn' and df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].median())
for col in df.select_dtypes(include=['object']).columns:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].mode()[0])

# کدگذاری
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

X = df.drop(columns=['Churn'])
y = df['Churn']

# تقسیم (همان random_state=42)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ۲. آموزش CTGAN روی کلاس اقلیت
minority_features = X_train_raw[y_train == 1].reset_index(drop=True)
n_synthetic = int(sum(y_train == 0) - sum(y_train == 1))

discrete_columns = ['PreferredLoginDevice', 'PreferredPaymentMode', 
                    'Gender', 'PreferedOrderCat', 'MaritalStatus']

print("🔧 آموزش CTGAN... لطفاً صبر کنید...")
ctgan = CTGAN(epochs=200, batch_size=200, verbose=False)
ctgan.fit(minority_features, discrete_columns=discrete_columns)

# ۳. تولید نمونه مصنوعی
print("🎲 تولید نمونه‌های مصنوعی...")
synthetic_features = ctgan.sample(n_synthetic)
synthetic_labels = pd.Series([1] * n_synthetic, name='Churn')

# ۴. ترکیب داده‌ها
X_combined_raw = pd.concat([X_train_raw, synthetic_features], ignore_index=True)
y_combined = pd.concat([y_train, synthetic_labels], ignore_index=True)

print(f"\n✅ داده ترکیبی: {len(X_combined_raw)} رکورد")
print(f"   توزیع کلاس‌ها: {y_combined.value_counts().to_dict()}")

# ۵. نرمال‌سازی با scaler گام ۲
with open('preprocessed_data.pkl', 'rb') as f:
    step2 = pickle.load(f)
    scaler = step2['scaler']

X_train_balanced = pd.DataFrame(
    scaler.transform(X_combined_raw),
    columns=X_combined_raw.columns
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test_raw),
    columns=X_test_raw.columns
)

# ===== ۶. ذخیره فایل (مهم‌ترین بخش) =====
with open('balanced_data.pkl', 'wb') as f:
    pickle.dump({
        'X_train_balanced': X_train_balanced,
        'y_train_balanced': y_combined,
        'X_test': X_test_scaled,
        'y_test': y_test,
        'scaler': scaler,
        'feature_names': X_combined_raw.columns.tolist()
    }, f)

print("\n✅ فایل balanced_data.pkl با موفقیت ذخیره شد.")
print("🎯 حالا می‌توانید فایل step4_models.py را اجرا کنید.")