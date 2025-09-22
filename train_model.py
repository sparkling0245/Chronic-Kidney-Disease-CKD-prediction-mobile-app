import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionfrom sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical

# Load dataset
df = pd.read_csv('your_dataset.csv')  # replace with your actual filename

# Features (excluding 'gender' or 'sex')
features = ['age', 'bp', 'sg', 'al', 'bgr', 'bu', 'sc', 'hemo']
df = df[features + ['classification']].dropna()

# Convert target
df['classification'] = df['classification'].map({'ckd': 1, 'notckd': 0}).astype(int)

# Split features and target
X = df[features]
y = df['classification']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, 'scaler.pkl')

# Logistic Regressionprint("Training Logistic Regression...")
log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)
y_pred_log = log_model.predict(X_test_scaled)
acc_log = accuracy_score(y_test, y_pred_log)
print(f"✅ Logistic Regression Accuracy: {acc_log:.2f}")
joblib.dump(log_model, 'model_logistic.pkl')

# Random Forest
print("Training Random Forest...")
rf_model = RandomForestClassifier()
rf_model.fit(X_train_scaled, y_train)
y_pred_rf = rf_model.predict(X_test_scaled)
acc_rf = accuracy_score(y_test, y_pred_rf)
print(f"✅ Random Forest Accuracy: {acc_rf:.2f}")
joblib.dump(rf_model, 'model_rf.pkl')

# XGBoost
print("Training XGBoost...")
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train_scaled, y_train)
y_pred_xgb = xgb_model.predict(X_test_scaled)
acc_xgb = accuracy_score(y_test, y_pred_xgb)
print(f"✅ XGBoost Accuracy: {acc_xgb:.2f}")
joblib.dump(xgb_model, 'model_xgb.pkl')

# CNN
print("Training CNN...")
X_train_cnn = np.expand_dims(X_train_scaled, axis=-1)
X_test_cnn = np.expand_dims(X_test_scaled, axis=-1)
y_train_cat = to_categorical(y_train, num_classes=2)
y_test_cat = to_categorical(y_test, num_classes=2)

cnn_model = Sequential([
    Input(shape=(X_train_scaled.shape[1], 1)),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(2, activation='softmax')
])

cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
cnn_model.fit(X_train_cnn, y_train_cat, epochs=20, batch_size=16, verbose=0)

loss, acc_cnn = cnn_model.evaluate(X_test_cnn, y_test_cat, verbose=0)
print(f"✅ CNN Accuracy: {acc_cnn:.2f}")
cnn_model.save('model_cnn.h5')

print("🎉 All models trained, saved, and evaluated.")
