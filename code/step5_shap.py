import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import shap
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("گام ۵: تفسیرپذیری مدل XGBoost با SHAP (نسخه نهایی)")
print("=" * 60)

# ۱. بارگذاری داده و مدل
with open('balanced_data.pkl', 'rb') as f:
    data = pickle.load(f)
    X_test = data['X_test']
    feature_names = data['feature_names']

with open('trained_models.pkl', 'rb') as f:
    models_data = pickle.load(f)
    model = models_data['models']['XGBoost']

print("✅ مدل XGBoost و داده آزمون بارگذاری شدند.")

# ۲. محاسبه مقادیر SHAP
print("\n🔧 محاسبه مقادیر SHAP...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# ۳. نمودار خلاصه (Summary Plot - Beeswarm)
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
plt.title('نمودار SHAP: تأثیر ویژگی‌ها بر پیش‌بینی ریزش', fontsize=14)
plt.tight_layout()
plt.savefig('06_shap_summary.png', dpi=300, bbox_inches='tight')
print("✅ نمودار SHAP Summary در 06_shap_summary.png ذخیره شد.")
plt.close() # بستن نمودار

# ۴. نمودار اهمیت ویژگی‌ها (Bar Plot)
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, feature_names=feature_names, plot_type="bar", show=False)
plt.title('اهمیت ویژگی‌ها بر اساس مقادیر SHAP', fontsize=14)
plt.tight_layout()
plt.savefig('07_shap_bar.png', dpi=300, bbox_inches='tight')
print("✅ نمودار SHAP Bar در 07_shap_bar.png ذخیره شد.")
plt.close() # بستن نمودار

# ۵. استخراج ۵ ویژگی برتر
print("\n" + "="*60)
print("🏆 ۵ ویژگی برتر مؤثر بر ریزش مشتری:")
print("="*60)
mean_shap = np.abs(shap_values).mean(axis=0)
feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Mean_SHAP': mean_shap
}).sort_values(by='Mean_SHAP', ascending=False)

print(feature_importance.head(5).to_string(index=False))

# ۶. ذخیره نتایج SHAP
with open('shap_results.pkl', 'wb') as f:
    pickle.dump({
        'shap_values': shap_values,
        'feature_importance': feature_importance,
        'X_test': X_test
    }, f)
    
print("\n✅ نتایج SHAP در shap_results.pkl ذخیره شد.")
print("🎯 گام ۵ کامل شد. تمام کدهای پیاده‌سازی با موفقیت اجرا شدند!")