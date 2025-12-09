# Facial Emotion Recognition Model

This project implements a Convolutional Neural Network (CNN) using TensorFlow and Keras to recognize facial emotions. The model is trained on the FER2013 dataset and can classify images into one of seven emotions: Angry, Disgust, Fear, Happy, Neutral, Sad, and Surprise.

## Project Overview

Facial emotion recognition is a technology that analyzes facial expressions to identify human emotions. This project builds a deep learning model capable of taking a grayscale image of a face (48x48 pixels) and predicting the corresponding emotion.

## Dataset

The model is trained on the **FER2013** dataset.
- **Image Size**: 48x48 pixels (Grayscale)
- **Classes**: 7 (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise)
- **Structure**:
    - `train/`: Training images organized by class.
    - `validation/`: Validation images organized by class.

## Model Architecture

The model is a Sequential CNN with the following structure:

1.  **Input Layer**: Accepts 48x48x1 grayscale images.
2.  **Data Augmentation**:
    - Rescaling (1/255)
    - Random Flip (Horizontal)
    - Random Zoom (0.1)
    - Random Rotation (0.1)
3.  **Convolutional Blocks**:
    - **Block 1**: 2x Conv2D (64 filters), BatchNormalization, MaxPooling2D, Dropout (0.25)
    - **Block 2**: 2x Conv2D (128 filters), BatchNormalization, MaxPooling2D, Dropout (0.25)
    - **Block 3**: 2x Conv2D (256 filters), BatchNormalization, MaxPooling2D, Dropout (0.25)
4.  **Dense Layers**:
    - GlobalAveragePooling2D
    - Dense (256 units, ReLU activation)
    - Dropout (0.25)
    - Output Layer: Dense (7 units, Softmax activation)

## Training Configuration

- **Optimizer**: Adam
- **Loss Function**: Sparse Categorical Crossentropy
- **Metrics**: Sparse Categorical Accuracy
- **Callbacks**:
    - `ModelCheckpoint`: Saves the best model based on validation loss.
    - `EarlyStopping`: Stops training if validation loss doesn't improve.
    - `ReduceLROnPlateau`: Reduces learning rate when validation loss plateaus.

## How to Improve Model Accuracy

To improve the performance of the facial emotion recognition model, you can manipulate several factors ranging from data preprocessing to model architecture and training hyperparameters.

### 1. Dataset & Preprocessing
- **Data Augmentation**: Increase the variety of training data by applying more aggressive transformations (e.g., brightness adjustments, shearing, translation). This helps the model generalize better.
- **Class Balancing**: If the dataset has imbalanced classes (e.g., significantly more "Happy" images than "Disgust"), use techniques like oversampling the minority class or using class weights during training.
- **Face Alignment**: Pre-process images to align faces (e.g., centering eyes) before feeding them into the model. This reduces variance in the input data.
- **Input Resolution**: While FER2013 is 48x48, using higher resolution images (if available) with deeper models might capture more subtle facial features.

### 2. Model Architecture
- **Deeper Networks**: Add more convolutional layers or blocks to capture more complex features. However, be mindful of overfitting.
- **Transfer Learning**: Instead of training from scratch, use pre-trained models like **VGG16**, **ResNet50**, or **MobileNet** (fine-tuned on the emotion dataset). These models have already learned rich feature representations from ImageNet.
- **Attention Mechanisms**: Implement attention layers (e.g., Squeeze-and-Excitation blocks) to help the model focus on important parts of the face (eyes, mouth).

### 3. Hyperparameters
- **Learning Rate**: The learning rate is crucial. If it's too high, the model might diverge; if too low, it might learn too slowly. Use learning rate schedulers (like `ReduceLROnPlateau` or `ExponentialDecay`) to adjust it dynamically.
- **Batch Size**: Experiment with different batch sizes (e.g., 32, 64, 128). Smaller batches can provide a regularizing effect, while larger batches provide more stable gradient estimates.
- **Dropout Rates**: Adjust dropout rates to balance between underfitting and overfitting.

### 4. Regularization
- **L1/L2 Regularization**: Add weight regularization to the Dense or Conv2D layers to prevent the weights from becoming too large.
- **Label Smoothing**: Use label smoothing in the loss function to prevent the model from becoming over-confident in its predictions, which can improve generalization.

## Usage

1.  **Training**: Run the `Model_building.ipynb` notebook to train the model.
2.  **Inference**: Use `FacialExpressionRecognition.ipynb` or `Webcam.ipynb` to test the model on new images or a live webcam feed.
