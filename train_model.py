import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.models import load_model

# Set paths
train_path = "C:\\sign_language_project\\dataset"
model_path = "model/cnn_model.h5"

# Load and preprocess images
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    horizontal_flip=False,  
    fill_mode='nearest'
)

train_generator = datagen.flow_from_directory(
    train_path,
    target_size=(31, 31),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    train_path,
    target_size=(31, 31),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# Build a simple CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(31,31,3)),
    MaxPooling2D(),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(train_generator.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_generator, validation_data=val_generator, epochs=15)

# Save model
os.makedirs("model", exist_ok=True)
model.save(model_path)
print(f"✅ Model saved to {model_path}")
