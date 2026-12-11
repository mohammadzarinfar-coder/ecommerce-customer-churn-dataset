import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle

# ===== ۱. بارگذاری داده =====
df = pd.read_excel('churn_retail.xlsx', sheet_name='E Comm')
print(f"✅ داده اولیه: {df.shape[0]} رکورد، {df.shape[1]} ستون")

# ===== ۲. حذف ستون بی‌فایده =====
df = df.drop(columns=['CustomerID'])
print(f"✅ ستون CustomerID حذف شد. ستون‌های باقی‌مانده: {df.shape[1]}")

# ===== ۳. بررسی مقادیر گمشده =====
print("\n📊 مقادیر گمشده قبل از درون‌یابی:")
missing = df.isnull().sum()
missing = missing[missing > 0]
if len(missing) > 0:
    print(missing)
else:
    print("هیچ مقدار گمشده‌ای وجود ندارد.")

# ===== ۴. درون‌یابی مقادیر گمشده =====
# ستون‌های عددی: با میانه
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'Churn' in numeric_cols:
    numeric_cols.remove('Churn')

for col in numeric_cols:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"  - {col}: {df[col].isnull().sum()} مقدار گمشده با میانه ({median_val:.2f}) پر شد.")

# ستون‌های دسته‌ای: با مد
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)
        print(f"  - {col}: {df[col].isnull().sum()} مقدار گمشده با مد ({mode_val}) پر شد.")

print("\n✅ درون‌یابی کامل شد. مقادیر گمشده باقی‌مانده:", df.isnull().sum().sum())

# ===== ۵. کدگذاری ویژگی‌های دسته‌ای =====
print("\n🔤 کدگذاری ویژگی‌های دسته‌ای:")
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    print(f"  - {col}: به {len(le.classes_)} دسته تبدیل شد.")

# ===== ۶. جداسازی ویژگی‌ها و هدف =====
X = df.drop(columns=['Churn'])
y = df['Churn']

print(f"\n✅ ویژگی‌ها: {X.shape[1]} ستون")
print(f"✅ هدف: {y.shape[0]} رکورد")

# ===== ۷. نرمال‌سازی ویژگی‌های عددی =====
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print("\n✅ نرمال‌سازی با StandardScaler انجام شد.")
print(f"میانگین داده‌های نرمال‌شده (باید نزدیک صفر باشد): {X_scaled.mean().mean():.4f}")
print(f"انحراف معیار (باید نزدیک ۱ باشد): {X_scaled.std().mean():.4f}")

# ===== ۸. تقسیم داده به آموزش و آزمون =====
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print("\n📊 تقسیم داده:")
print(f"  - آموزش: {X_train.shape[0]} رکورد ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"  - آزمون: {X_test.shape[0]} رکورد ({X_test.shape[0]/len(X)*100:.1f}%)")
print(f"  - توزیع کلاس در آموزش: {y_train.value_counts().to_dict()}")
print(f"  - توزیع کلاس در آزمون: {y_test.value_counts().to_dict()}")

# ===== ۹. ذخیره داده‌های پیش‌پردازش‌شده =====
with open('preprocessed_data.pkl', 'wb') as f:
    pickle.dump({
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
        'feature_names': X.columns.tolist()
    }, f)

print("\n✅ داده‌های پیش‌پردازش‌شده در فایل preprocessed_data.pkl ذخیره شد.")
print("🎯 آماده برای گام بعدی: متعادل‌سازی با CTGAN")