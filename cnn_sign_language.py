# cnn_sign_language.py
import os
import cv2
import numpy as np
import pickle
import joblib
import tensorflow as tf
from keras.models import Model
from keras.layers import Bidirectional, LSTM, Attention, Flatten, Dense, Conv2D, MaxPooling2D, Input, Lambda
from keras.layers import Reshape
from keras.callbacks import ModelCheckpoint, EarlyStopping
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'

# ========================
# CONFIG
# ========================
IMG_SIZE = (31, 31)
languages = ["gujarati"]
base_path = "dataset"

def preprocess_image(img):
    """Preprocess an image: grayscale, resize, normalize"""
    if len(img.shape) == 3:  # Convert BGR/RGB to Gray
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype("float32") / 255.0
    img = img.reshape((*IMG_SIZE, 1))
    return img

# ========================
# TRAINING LOOP
# ========================
for lang in languages:
    print(f"\n🔁 Loading and training on {lang.upper()} dataset")
    data_path = f"{base_path}/{lang}/train"
    X, y, class_map = [], [], {}

    # Load dataset
    for idx, folder in enumerate(sorted(os.listdir(data_path))):
        class_map[idx] = folder
        for file in os.listdir(os.path.join(data_path, folder)):
            img_path = os.path.join(data_path, folder, file)
            img = cv2.imread(img_path)
            if img is None: 
                continue
            X.append(preprocess_image(img))
            y.append(idx)

    # Convert to numpy arrays
    X = np.array(X).reshape(-1, IMG_SIZE[0], IMG_SIZE[1], 1)
    y = np.array(y)
    y_categorical = to_categorical(y)

    # ✅ Save class map (for inference consistency)
    with open(f"class_map_{lang}.pkl", "wb") as f:
        pickle.dump(class_map, f)
    print(f"📁 Class map saved as class_map_{lang}.pkl")

    # Train-test split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42
    )
    y_train_raw = np.argmax(y_train, axis=1)
    y_val_raw = np.argmax(y_val, axis=1)

    # ========================
    # CNN + BiLSTM + Attention Model
    # ========================
    input_layer = Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 1))
    x = Conv2D(32, (3,3), activation='relu', padding='same')(input_layer)
    x = MaxPooling2D((2,2))(x)
    x = Flatten()(x)
    x = Dense(128, activation='relu', name="dense_128")(x)

    def expand_dims_axis1(tensor):
        return tf.expand_dims(tensor, axis=1)

    x = Reshape((1, 128))(x)
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    attention = Attention()([x, x])
    attention = Flatten()(attention)

    output = Dense(len(class_map), activation='softmax')(attention)
    model = Model(input_layer, output)

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    checkpoint = ModelCheckpoint(f"cnn_model_{lang}.keras", monitor='val_accuracy', save_best_only=True, verbose=1)
    early_stop = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1)

    # Train CNN
    model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=64,
        validation_data=(X_val, y_val),
        callbacks=[checkpoint, early_stop]
    )

    # Save final model
    model.save(f"cnn_model_{lang}.keras")
    print(f"📁 CNN model saved as cnn_model_{lang}.keras")

    # ========================
    # Evaluation
    # ========================
    print("📊 Evaluation:")
    loss, acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"✅ {lang.upper()} Accuracy: {acc*100:.2f}%")

    # ========================
    # Feature Extraction for SVM
    # ========================
    feature_extractor = Model(inputs=model.input, outputs=model.get_layer('dense_128').output)

    X_train_feat = feature_extractor.predict(X_train)
    X_val_feat = feature_extractor.predict(X_val)

    # Train SVM
    svm_model = SVC(kernel='linear', probability=True)
    svm_model.fit(X_train_feat, y_train_raw)

    # Save SVM model
    svm_filename = f"svm_model_{lang}.joblib"
    joblib.dump(svm_model, svm_filename)
    print(f"📁 SVM model saved as {svm_filename}")

# Show CNN model summary
model.summary()




# import os
# import cv2
# import numpy as np
# import pickle
# import joblib
# import tensorflow as tf
# from keras.models import load_model, Model

# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'

# IMG_SIZE = (31, 31)
# LANGUAGE = 'gujarati'

# # Load class map
# with open(f"class_map_{LANGUAGE}.pkl", "rb") as f:
#     class_map = pickle.load(f)

# def expand_dims_axis1(tensor):
#     return tf.expand_dims(tensor, axis=1)

# # Load CNN+BiLSTM+Attention model
# model = load_model(f"cnn_model_{LANGUAGE}.keras", custom_objects={'expand_dims_axis1': expand_dims_axis1})

# # Feature extractor model from 'dense_128' layer
# feature_extractor = Model(inputs=model.input, outputs=model.get_layer('dense_128').output)

# # Load SVM classifier
# svm_model = joblib.load(f"svm_model_{LANGUAGE}.joblib")

# def preprocess_image(img):
#     if len(img.shape) == 3:
#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     else:
#         gray = img
#     resized = cv2.resize(gray, IMG_SIZE)
#     normalized = resized.astype("float32") / 255.0
#     return normalized.reshape((1, IMG_SIZE[0], IMG_SIZE[1], 1))

# cap = cv2.VideoCapture(0)
# if not cap.isOpened():
#     print("Error: Could not open webcam.")
#     exit()

# print("Press 'q' to quit.")

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Failed to grab frame.")
#         break

#     processed = preprocess_image(frame)
#     features = feature_extractor.predict(processed)
#     pred_idx = svm_model.predict(features)[0]
#     pred_label = class_map.get(pred_idx, str(pred_idx))

#     cv2.putText(frame, f"Prediction: {pred_label}", (10, 40),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

#     cv2.imshow("Gujarati Sign Language Recognition", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()

