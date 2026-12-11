import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import f1_score, accuracy_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

print("=" * 60)
print("گام ۶: بررسی نوآوری (مقایسه CTGAN با SMOTE و محاسبه Macro F1)")
print("=" * 60)

# ۱. بارگذاری داده‌های متعادل‌شده با CTGAN (روش ما)
with open('balanced_data.pkl', 'rb') as f:
    data_ctgan = pickle.load(f)
    X_test = data_ctgan['X_test']
    y_test = data_ctgan['y_test']
    X_train_ctgan = data_ctgan['X_train_balanced']
    y_train_ctgan = data_ctgan['y_train_balanced']

# ۲. بارگذاری داده خام (برای اعمال SMOTE)
with open('preprocessed_data.pkl', 'rb') as f:
    data_raw = pickle.load(f)
    X_train_raw = data_raw['X_train'] 
    y_train_raw = data_raw['y_train']

# ۳. ارزیابی مدل ما (CTGAN + XGBoost)
with open('trained_models.pkl', 'rb') as f:
    models = pickle.load(f)['models']
    xgb_ctgan = models['XGBoost']

y_pred_ctgan = xgb_ctgan.predict(X_test)
macro_f1_ctgan = f1_score(y_test, y_pred_ctgan, average='macro')
binary_f1_ctgan = f1_score(y_test, y_pred_ctgan, average='binary')
acc_ctgan = accuracy_score(y_test, y_pred_ctgan)

print("\n✅ نتایج مدل پیشنهادی (CTGAN + XGBoost):")
print(f"   - Accuracy: {acc_ctgan:.4f}")
print(f"   - Macro F1: {macro_f1_ctgan:.4f}")
print(f"   - Binary F1 (Churn): {binary_f1_ctgan:.4f}")

# ۴. اجرای روش سنتی (SMOTE) برای مقایسه
print("\n🔧 اجرای روش سنتی SMOTE برای مقایسه...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_raw, y_train_raw)

xgb_smote = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, 
                          subsample=0.8, colsample_bytree=0.8, random_state=42)
xgb_smote.fit(X_train_smote, y_train_smote)

y_pred_smote = xgb_smote.predict(X_test)
macro_f1_smote = f1_score(y_test, y_pred_smote, average='macro')
binary_f1_smote = f1_score(y_test, y_pred_smote, average='binary')
acc_smote = accuracy_score(y_test, y_pred_smote)

print("\n❌ نتایج روش سنتی (SMOTE + XGBoost):")
print(f"   - Accuracy: {acc_smote:.4f}")
print(f"   - Macro F1: {macro_f1_smote:.4f}")
print(f"   - Binary F1 (Churn): {binary_f1_smote:.4f}")

# ۵. مقایسه نهایی (نوآوری ما)
print("\n" + "=" * 60)
print("🏆 اثبات نوآوری (Contribution):")
print("=" * 60)
print(f"بهبود Accuracy با CTGAN نسبت به SMOTE: {(acc_ctgan - acc_smote)*100:.2f} درصد")
print(f"بهبود Macro F1 با CTGAN نسبت به SMOTE: {(macro_f1_ctgan - macro_f1_smote)*100:.2f} درصد")
print(f"بهبود Binary F1 با CTGAN نسبت به SMOTE: {(binary_f1_ctgan - binary_f1_smote)*100:.2f} درصد")