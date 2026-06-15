MNIST Digit Recognizer — Deep Learning using CNN

A Deep Learning-based Handwritten Digit Recognition System developed using Convolutional Neural Networks (CNN) on the famous MNIST dataset. The project is designed to accurately classify handwritten digits (0–9) by learning visual patterns and pixel-level features from grayscale images.

The model was built completely using TensorFlow and Keras, implementing multiple convolutional, pooling, and dense neural network layers to achieve high classification performance. The CNN architecture automatically extracts important image features such as edges, curves, and digit structures, making the model highly effective for image recognition tasks.

The project demonstrates practical implementation of Deep Learning concepts including:

* Image preprocessing
* Convolutional Neural Networks (CNN)
* Activation functions
* Max Pooling
* Flattening layers
* Dropout regularization
* Model evaluation and visualization

The trained model achieved approximately 99% accuracy on the MNIST handwritten digit dataset, making it a strong example of computer vision and deep learning applications.

Key Features

* Handwritten digit classification (0–9)
* CNN architecture built using TensorFlow/Keras
* High accuracy image recognition system
* Training and validation accuracy visualization
* Loss curve analysis
* Model saving and reusability
* Efficient image preprocessing pipeline

Project Workflow

1. Load MNIST dataset
2. Normalize and preprocess image data
3. Build CNN architecture
4. Train the neural network
5. Evaluate model performance
6. Generate accuracy and loss plots
7. Save trained model for future predictions

Output Files

* accuracy_loss_plot.png → Visualization of training & validation performance
* mnist_cnn_model.h5 → Saved trained CNN model

Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* Matplotlib

Applications

* Handwritten digit recognition systems
* Bank cheque digit recognition
* Postal code recognition
* OCR (Optical Character Recognition)
* AI-based image classification systems

Run the Project
pip install -r requirements.txt
python mnist_cnn.py

This project highlights the practical use of Deep Learning and Computer Vision techniques for solving real-world image classification problems using Convolutional Neural Networks.