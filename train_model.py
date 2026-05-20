import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, BatchNormalization, Input, Conv3D, MaxPooling3D, Reshape
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Custom Utils
from utils.preprocessing import load_dataset, apply_pca, create_patches
from utils.metrics import calculate_metrics

def build_2d_cnn(input_shape, num_classes):
    model = Sequential()
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape, padding='same'))
    model.add(BatchNormalization())
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(Dropout(0.25))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])
    return model

def build_3d_cnn(input_shape, num_classes):
    # input_shape should be (windowSize, windowSize, numComponents, 1)
    model = Sequential()
    model.add(Conv3D(16, (3, 3, 3), activation='relu', input_shape=input_shape, padding='same'))
    model.add(BatchNormalization())
    model.add(Conv3D(32, (3, 3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(Dropout(0.25))
    model.add(Flatten())
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])
    return model

def plot_training_history(history, save_path):
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

if __name__ == "__main__":
    print("Starting Model Training Pipeline...")
    
    # Example paths (Replace with actual paths during run)
    DATA_PATH = "indian_pines/Indian_pines_corrected.mat"
    GT_PATH = "indian_pines/Indian_pines_gt.mat"
    
    if not os.path.exists(DATA_PATH) or not os.path.exists(GT_PATH):
        print("Dataset not found. Please place dataset in indian_pines folder.")
        # We will create dummy data to ensure the script runs for demonstration
        print("Generating dummy data for testing the pipeline...")
        X = np.random.rand(145, 145, 200)
        y = np.random.randint(0, 17, (145, 145))
    else:
        X = load_dataset(DATA_PATH)
        y = load_dataset(GT_PATH)
        
    print(f"Original Data Shape: {X.shape}")
    
    # 1. Apply PCA
    print("Applying PCA...")
    X_pca, _ = apply_pca(X, num_components=30)
    print(f"PCA Data Shape: {X_pca.shape}")
    
    # 2. Extract Patches
    window_size = 5
    print(f"Extracting patches (window size={window_size})...")
    X_patches, y_patches = create_patches(X_pca, y, window_size=window_size)
    print(f"Patches Data Shape: {X_patches.shape}")
    print(f"Labels Shape: {y_patches.shape}")
    
    # 3. Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(X_patches, y_patches, test_size=0.3, random_state=42)
    
    # 4. Build Model (2D CNN example)
    num_classes = len(np.unique(y_patches))
    print(f"Building model for {num_classes} classes...")
    model = build_2d_cnn((window_size, window_size, 30), num_classes)
    
    # 5. Callbacks
    os.makedirs('saved_models', exist_ok=True)
    filepath = 'saved_models/best_model.keras'
    checkpoint = ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, verbose=1, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001)
    
    # 6. Train
    print("Starting training...")
    history = model.fit(X_train, y_train, 
                        batch_size=64, 
                        epochs=50, 
                        validation_data=(X_test, y_test), 
                        callbacks=[checkpoint, early_stopping, reduce_lr])
                        
    # 7. Evaluate
    y_pred = np.argmax(model.predict(X_test), axis=-1)
    metrics = calculate_metrics(y_test, y_pred)
    print(f"Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"Kappa Score: {metrics['kappa']:.4f}")
    
    # 8. Save artifacts
    os.makedirs('static/outputs', exist_ok=True)
    plot_training_history(history, 'static/outputs/training_history.png')
    print("Training finished successfully.")
