import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# تنظیم فونت
plt.rcParams['font.family'] = 'sans-serif'

# ===== ۱. بارگذاری داده از شیت E Comm =====
df = pd.read_excel('churn_retail.xlsx', sheet_name='E Comm')

print("=" * 50)
print(f"تعداد رکوردها: {df.shape[0]}")
print(f"تعداد ویژگی‌ها: {df.shape[1]}")
print("=" * 50)

# ===== ۲. نمایش ۵ رکورد اول =====
print("\n۵ رکورد اول داده:")
print(df.head())

# ===== ۳. نمایش نام ستون‌ها =====
print("\nنام تمام ستون‌ها:")
for col in df.columns:
    print(f"- {col}")

# ===== ۴. پیدا کردن ستون هدف =====
possible_targets = ['Churn', 'churn', 'Attrition_Flag', 'Exited']
target_col = None
for t in possible_targets:
    if t in df.columns:
        target_col = t
        break

if target_col is None:
    print("\n⚠️ ستون هدف پیدا نشد! لطفاً از لیست بالا نام ستون هدف را بگویید.")
else:
    print(f"\n✅ ستون هدف شناسایی شد: {target_col}")
    
    # تبدیل مقادیر متنی به عددی اگر لازم بود
    if df[target_col].dtype == 'object':
        print(f"تبدیل مقادیر متنی {target_col} به عددی...")
        df[target_col] = df[target_col].map({'Yes': 1, 'No': 0, 'Existing Customer': 0, 'Attrited Customer': 1})
    
    print(f"\nتوزیع متغیر هدف ({target_col}):")
    print(df[target_col].value_counts())
    
    # محاسبه درصد ریزش
    try:
        churn_rate = df[target_col].mean() * 100
        print(f"\nدرصد ریزش‌کرده‌ها: {churn_rate:.2f}%")
    except:
        print("\n⚠️ نتوانستم درصد ریزش را محاسبه کنم.")

    # ===== ۵. رسم نمودار توزیع کلاس =====
    plt.figure(figsize=(8, 5))
    sns.countplot(x=target_col, data=df, palette='Set2')
    plt.title('توزیع متغیر هدف - قبل از متعادل‌سازی', fontsize=14)
    plt.xlabel(f'{target_col}')
    plt.ylabel('تعداد مشتریان')
    plt.tight_layout()
    plt.savefig('01_class_distribution.png', dpi=300)
    print("\n✅ نمودار توزیع کلاس در فایل 01_class_distribution.png ذخیره شد.")
    plt.show()

# ===== ۶. بررسی مقادیر گمشده =====
missing = df.isnull().sum()
missing = missing[missing > 0]
if len(missing) > 0:
    print("\nمقادیر گمشده در ستون‌های:")
    print(missing)
else:
    print("\n✅ هیچ مقدار گمشده‌ای در داده وجود ندارد.")

# ===== ۷. آمار توصیفی =====
print("\nآمار توصیفی ویژگی‌های عددی (خلاصه):")
print(df.describe().T[['mean', 'std', 'min', 'max']])