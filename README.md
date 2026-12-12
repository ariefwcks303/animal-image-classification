
# Animal Image Classification

A deep learning application that classifies animal images into 10 categories using Transfer Learning with MobileNetV2.

The application is built with TensorFlow and deployed as an interactive web interface using Streamlit.

## Project Overview

This project demonstrates an end-to-end image classification workflow, from dataset preparation and model development to inference and web application deployment.

Users can upload an animal image and receive:
- Predicted animal category.
- Prediction confidence score.
- Probability distribution across all 10 animal classes.
- Interactive probability visualization.

## Supported Animal Classes

The model recognizes the following 10 animal categories:

1. Butterfly
2. Crab
3. Dolphin
4. Elephant
5. Frog
6. Giraffe
7. Grasshopper
8. Owl
9. Penguin
10. Snake

## Model Architecture

This project uses Transfer Learning with MobileNetV2 as the base feature extractor.

### Architecture Overview

- **Input Shape:** 150 × 150 × 3 (RGB)
- **Base Model:** MobileNetV2
- **Pre-trained Weights:** ImageNet
- **Base Model Configuration:** `include_top=False`
- **Base Model Training:** Frozen
- **Classification Head:**
  - Conv2D
  - MaxPooling2D
  - Flatten
  - Dense (256 units, ReLU activation)
  - Dropout (0.3)
  - Dense (10 units, Softmax activation)

### Image Preprocessing

- Convert input images to RGB.
- Resize images to 150 × 150 pixels.
- Convert images into NumPy arrays.
- Add a batch dimension before inference.
- Normalize pixel values using the model's internal Rescaling layer.

### Prediction

The model produces a probability distribution across the 10 animal classes using the Softmax activation function.

The class with the highest predicted probability is selected as the final prediction.

## Technologies Used

- **Programming Language:** Python
- **Deep Learning Framework:** TensorFlow / Keras
- **Pre-trained Architecture:** MobileNetV2
- **Numerical Computing:** NumPy
- **Image Processing:** Pillow
- **Web Application:** Streamlit
- **Development Environment:** Jupyter Notebook


## Project Structure

```text
animal-image-classification/
│
├── assets/
│   └── tests_images/
│       └── sample animal images
│
├── models/
│   └── my_model.keras
│
├── app.py
├── class_names.json
├── notebook_img_classification.ipynb
├── requirements.txt
├── test_inference.py
├── test_model.py
├── .gitignore
└── README.md
```


## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/animal-image-classification.git
cd animal-image-classification
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your default browser.

### 5. Upload an Image

Upload an image of one of the supported animal classes to get:
- Predicted animal category.
- Prediction confidence.
- Class probability distribution.
- Probability chart.


## Model Evaluation

The model was evaluated using a separate test dataset containing 1,010 images across 10 animal classes.

The evaluation process included:
- Model prediction on the test dataset.
- Accuracy measurement.
- Classification report, including precision, recall, and F1-score.
- Class-level performance analysis.

> **Data Leakage Consideration**
>
> Data augmentation was performed before splitting the dataset into training, validation, and test sets. Consequently, augmented variations of the same original images may appear across different subsets.
>
> This introduces a potential data leakage issue, which may lead to optimistic evaluation results. Therefore, the reported test performance should be interpreted with caution.

## Application Testing

The Streamlit application was tested locally with the following scenarios:

- [x] JPG image upload.
- [x] PNG image upload.
- [x] Grayscale image handling.
- [x] High-resolution image handling.
- [x] Prediction output and confidence display.
- [x] Probability distribution for all 10 classes.
- [x] Probability chart visualization.
- [x] Invalid file type rejection.

A smoke test using one sample image per animal class also produced the expected prediction for all 10 samples.

**Note:** The 10-image smoke test verifies basic inference functionality. It does not represent the model's overall classification accuracy.


## Limitations

- The model is limited to 10 predefined animal categories.
- Images belonging to unsupported categories may still be classified into one of the available classes.
- Prediction confidence represents the model's output probability and should not be interpreted as a guarantee of prediction correctness.
- Potential data leakage during dataset preparation may affect the reliability of the reported evaluation results.
- Model performance may vary depending on image quality, lighting, background, and animal positioning.


## Future Improvements

- Redesign the dataset splitting process to prevent data leakage.
- Apply data augmentation only to the training dataset.
- Evaluate model generalization using a leakage-free test dataset.
- Improve model robustness across different image conditions.
- Add automated testing for application components.
- Explore model optimization for faster inference and deployment.
