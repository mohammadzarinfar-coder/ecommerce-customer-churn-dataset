import pandas as pd

xls = pd.ExcelFile('churn_retail.xlsx')
print("شیت‌های موجود در فایل:")
for sheet in xls.sheet_names:
    print(f"- {sheet}")