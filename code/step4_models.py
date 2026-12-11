import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
import time
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'sans-serif'
sns.set_style("whitegrid")

print("=" * 60)
print("گام ۴: آموزش و ارزیابی مدل‌های تقویت گرادیان")
print("=" * 60)

# ۱. بارگذاری داده متعادل
with open('balanced_data.pkl', 'rb') as f:
    data = pickle.load(f)

X_train = data['X_train_balanced']
y_train = data['y_train_balanced']
X_test = data['X_test']
y_test = data['y_test']

print(f"✅ داده آموزش: {X_train.shape[0]} رکورد")
print(f"✅ داده آزمون: {X_test.shape[0]} رکورد")

# ۲. تعریف مدل‌ها
models = {
    'XGBoost': XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        eval_metric='logloss'
    ),
    'CatBoost': CatBoostClassifier(
        iterations=300, depth=5, learning_rate=0.1,
        random_state=42, verbose=False
    ),
    'LightGBM': LGBMClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        verbose=-1
    )
}

# ۳. آموزش و ارزیابی
results = []
trained_models = {}

for name, model in models.items():
    print(f"\n🔧 آموزش {name}...")
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    results.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1,
        'AUC-ROC': auc,
        'Train Time (s)': train_time
    })
    trained_models[name] = model
    
    print(f"   ✅ دقت: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f} | زمان: {train_time:.2f}s")

# ===== ۴. ذخیره فوری مدل‌ها (قبل از رسم نمودار) =====
with open('trained_models.pkl', 'wb') as f:
    pickle.dump({
        'models': trained_models,
        'results': pd.DataFrame(results),
        'X_test': X_test,
        'y_test': y_test
    }, f)
print("\n✅ مدل‌های آموزش‌دیده در فایل trained_models.pkl ذخیره شدند.")

# ۵. جدول نتایج
results_df = pd.DataFrame(results)
print("\n" + "=" * 60)
print("📊 جدول مقایسه مدل‌ها:")
print("=" * 60)
print(results_df.to_string(index=False))

# ۶. نمودار مقایسه معیارها (بدون plt.show)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(metrics))
width = 0.25
colors = ['#3498DB', '#E74C3C', '#2ECC71']

for i, (name, _) in enumerate(models.items()):
    values = results_df[results_df['Model'] == name][metrics].values[0]
    ax.bar(x + i*width, values, width, label=name, color=colors[i])

ax.set_ylabel('امتیاز')
ax.set_title('مقایسه عملکرد مدل‌های تقویت گرادیان', fontsize=14)
ax.set_xticks(x + width)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.1)
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('03_models_comparison.png', dpi=300)
print("\n✅ نمودار مقایسه در 03_models_comparison.png ذخیره شد.")
plt.close() # بستن نمودار برای آزادسازی حافظه

# ۷. ماتریس درهم‌ریختگی
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, (name, model) in enumerate(trained_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                xticklabels=['عدم ریزش', 'ریزش'],
                yticklabels=['عدم ریزش', 'ریزش'])
    axes[i].set_title(f'{name}', fontsize=12)
    axes[i].set_xlabel('پیش‌بینی')
    axes[i].set_ylabel('واقعی')
plt.tight_layout()
plt.savefig('04_confusion_matrices.png', dpi=300)
print("✅ ماتریس‌های درهم‌ریختگی در 04_confusion_matrices.png ذخیره شد.")
plt.close()

# ۸. منحنی ROC
plt.figure(figsize=(8, 6))
for name, model in trained_models.items():
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.4f})', linewidth=2)

plt.plot([0, 1], [0, 1], 'k--', label='تصادفی')
plt.xlabel('نرخ مثبت کاذب (FPR)')
plt.ylabel('نرخ مثبت واقعی (TPR)')
plt.title('منحنی ROC مدل‌ها', fontsize=14)
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('05_roc_curves.png', dpi=300)
print("✅ منحنی‌های ROC در 05_roc_curves.png ذخیره شد.")
plt.close()

print("\n🎯 گام ۴ کامل شد. حالا فایل step5_shap.py را اجرا کنید.")