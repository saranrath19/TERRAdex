import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models, optimizers

# Ensure directories exist
os.makedirs('data', exist_ok=True)
os.makedirs('artifacts', exist_ok=True)

# Real-world Agronomic Soil Mapping for the 22 standard crops
CROP_SOIL_AFFINITY = {
    'rice': ['Clay', 'Alluvial', 'Loamy'],
    'maize': ['Loamy', 'Alluvial', 'Sandy'],
    'chickpea': ['Sandy', 'Loamy', 'Black'],
    'kidneybeans': ['Loamy', 'Clay'],
    'pigeonpeas': ['Black', 'Red', 'Loamy'],
    'mothbeans': ['Sandy', 'Red'],
    'mungbean': ['Loamy', 'Sandy'],
    'blackgram': ['Black', 'Clay', 'Loamy'],
    'lentil': ['Loamy', 'Alluvial'],
    'pomegranate': ['Loamy', 'Alluvial', 'Black'],
    'banana': ['Alluvial', 'Loamy', 'Clay'],
    'mango': ['Alluvial', 'Loamy', 'Red'],
    'grapes': ['Sandy', 'Loamy', 'Red'],
    'watermelon': ['Sandy', 'Loamy'],
    'muskmelon': ['Sandy', 'Loamy'],
    'apple': ['Loamy', 'Red'],
    'orange': ['Loamy', 'Alluvial', 'Red'],
    'papaya': ['Alluvial', 'Loamy', 'Sandy'],
    'coconut': ['Sandy', 'Alluvial', 'Red'],
    'cotton': ['Black', 'Alluvial', 'Loamy'],
    'jute': ['Alluvial', 'Clay', 'Loamy'],
    'coffee': ['Red', 'Loamy'],
}


def load_and_enrich_data(filepath='data/Crop_recommendation.csv'):
  if not os.path.exists(filepath):
    raise FileNotFoundError(
        f"Please place 'Crop_recommendation.csv' inside the '{filepath}'"
        ' folder.'
    )

  df = pd.read_csv(filepath)
  df['label'] = df['label'].str.lower().str.strip()

  # Enrich with realistic soil_type if the CSV lacks that column
  if 'soil_type' not in df.columns:
    np.random.seed(42)
    df['soil_type'] = df['label'].apply(
        lambda crop: np.random.choice(
            CROP_SOIL_AFFINITY.get(crop, ['Loamy', 'Alluvial'])
        )
    )
    print("Enriched dataset with agronomic 'soil_type' feature.")

  return df


def build_model(input_dim, num_classes):
  model = models.Sequential([
      layers.Input(shape=(input_dim,)),
      layers.Dense(256, kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
      layers.BatchNormalization(),
      layers.Activation('relu'),
      layers.Dropout(0.3),
      layers.Dense(128, kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
      layers.BatchNormalization(),
      layers.Activation('relu'),
      layers.Dropout(0.25),
      layers.Dense(64),
      layers.BatchNormalization(),
      layers.Activation('relu'),
      layers.Dense(num_classes, activation='softmax'),
  ])

  model.compile(
      optimizer=optimizers.Adam(learning_rate=0.001),
      loss='sparse_categorical_crossentropy',
      metrics=['accuracy'],
  )
  return model


def main():
  df = load_and_enrich_data()
  print(
      f'Loaded {len(df)} records across {df["label"].nunique()} unique crops.'
  )

  X = df[
      ['soil_type', 'N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
  ]
  y = df['label']

  # Encode target labels
  label_encoder = LabelEncoder()
  y_encoded = label_encoder.fit_transform(y)
  num_classes = len(label_encoder.classes_)

  # Stratified split ensures every crop is represented equally in train & test
  X_train, X_test, y_train, y_test = train_test_split(
      X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
  )

  # Preprocessing pipeline
  categorical_cols = ['soil_type']
  numerical_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

  preprocessor = ColumnTransformer(
      transformers=[
          ('num', StandardScaler(), numerical_cols),
          (
              'cat',
              OneHotEncoder(handle_unknown='ignore', sparse_output=False),
              categorical_cols,
          ),
      ]
  )

  X_train_proc = preprocessor.fit_transform(X_train)
  X_test_proc = preprocessor.transform(X_test)

  # Build & train model with production callbacks
  model = build_model(X_train_proc.shape[1], num_classes)

  model_callbacks = [
      callbacks.EarlyStopping(
          monitor='val_loss', patience=15, restore_best_weights=True, verbose=1
      ),
      callbacks.ReduceLROnPlateau(
          monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1
      ),
      callbacks.ModelCheckpoint(
          'artifacts/best_crop_model.keras',
          monitor='val_accuracy',
          save_best_only=True,
      ),
  ]

  history = model.fit(
      X_train_proc,
      y_train,
      validation_split=0.15,
      epochs=120,
      batch_size=32,
      callbacks=model_callbacks,
      verbose=1,
  )

  # Evaluation
  loss, acc = model.evaluate(X_test_proc, y_test, verbose=0)
  print(f'\nFinal Test Accuracy: {acc * 100:.2f}%')

  y_pred = np.argmax(model.predict(X_test_proc, verbose=0), axis=1)
  print('\nClassification Report:')
  print(
      classification_report(
          y_test, y_pred, target_names=label_encoder.classes_
      )
  )

  # Save Confusion Matrix Plot
  cm = confusion_matrix(y_test, y_pred)
  plt.figure(figsize=(14, 11))
  sns.heatmap(
      cm,
      annot=True,
      fmt='d',
      cmap='YlGnBu',
      xticklabels=label_encoder.classes_,
      yticklabels=label_encoder.classes_,
  )
  plt.title('Crop Recommendation Confusion Matrix')
  plt.ylabel('Actual Crop')
  plt.xlabel('Predicted Crop')
  plt.tight_layout()
  plt.savefig('artifacts/confusion_matrix.png', dpi=200)

  # Save artifacts
  joblib.dump(preprocessor, 'artifacts/preprocessor.pkl')
  joblib.dump(label_encoder, 'artifacts/label_encoder.pkl')
  print(
      "All model artifacts & evaluation metrics saved to 'artifacts/' folder."
  )


if __name__ == '__main__':
  main()