import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ---- Load Data ----
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
X_test  = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0
y_train = to_categorical(y_train, 10)
y_test  = to_categorical(y_test, 10)

# ---- Build CNN ----
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(10, activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ---- Train ----
history = model.fit(X_train, y_train, epochs=10, batch_size=128, validation_split=0.1)

# ---- Evaluate ----
loss, acc = model.evaluate(X_test, y_test)
print(f"\nTest Accuracy: {acc*100:.2f}%")

# ---- Plot Accuracy ----
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'],     label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title("Model Accuracy"); plt.xlabel("Epoch")
plt.ylabel("Accuracy"); plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'],     label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("Model Loss"); plt.xlabel("Epoch")
plt.ylabel("Loss"); plt.legend()

plt.tight_layout()
plt.savefig("accuracy_loss_plot.png")
plt.show()
print("Plot saved as accuracy_loss_plot.png")

# ---- Save Model ----
model.save("mnist_cnn_model.h5")
print("Model saved as mnist_cnn_model.h5")

# ---- Predict Sample ----
import numpy as np
predictions = model.predict(X_test[:5])
print("\nSample Predictions:", np.argmax(predictions, axis=1))
print("Actual Labels     :", np.argmax(y_test[:5], axis=1))