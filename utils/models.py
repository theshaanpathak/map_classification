import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv1D, Conv2D, Conv3D
from tensorflow.keras.layers import MaxPooling1D, MaxPooling2D, MaxPooling3D, BatchNormalization

def build_1d_cnn(input_shape, num_classes):
    """
    1D CNN for Spectral classification (Pixel-wise).
    Input shape: (Bands, 1)
    """
    model = Sequential([
        Conv1D(64, kernel_size=3, activation='relu', input_shape=input_shape, padding='same'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def build_2d_cnn(input_shape, num_classes):
    """
    2D CNN for Spatial classification (Band reduction prior).
    Input shape: (Window, Window, PCA_Bands)
    """
    model = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape, padding='same'),
        BatchNormalization(),
        Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Dropout(0.3),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def build_3d_cnn(input_shape, num_classes):
    """
    3D CNN for Spectral-Spatial classification.
    Input shape: (Window, Window, Bands, 1)
    """
    model = Sequential([
        Conv3D(16, kernel_size=(3, 3, 7), activation='relu', input_shape=input_shape, padding='same'),
        BatchNormalization(),
        Conv3D(32, kernel_size=(3, 3, 5), activation='relu', padding='same'),
        BatchNormalization(),
        Dropout(0.3),
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
