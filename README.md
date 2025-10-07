# Interactive Logistic Regression Trainer 🧠

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/)

An interactive web application built with Streamlit that demonstrates logistic regression using gradient descent on the Breast Cancer Wisconsin dataset. Perfect for educational purposes, allowing users to visualize and understand how binary classification models learn from data in real-time.

## 🌟 Key Features

### 📊 Live Training Visualization
- **Real-time loss curves**: Watch training and validation binary cross-entropy loss decrease over epochs
- **Interactive scatter plots**: Visualize predicted probabilities vs. actual binary labels
- **Convergence monitoring**: See how the model improves with each epoch

### 🎛️ Interactive Parameters
- **Learning Rate**: Adjust step size (0.00001 to 0.1) to see its impact on convergence
- **Batch Size**: Switch between full batch, mini-batch, or stochastic gradient descent
- **Max Epochs**: Control training duration with early stopping capability
- **Early Stop Patience**: Prevent overfitting with automatic training interruption

### 🩺 Tumor Classification Prediction
- **Sidebar Controls**: Adjust 30 tumor measurement features to classify tumors in real-time
- **Single Prediction Form**: Input specific tumor measurements for precise classification
- **Feature Understanding**: Learn which factors most influence tumor classification

### 📈 Educational Components
- **Concept Explanations**: Built-in sidebar explanations of gradient descent, binary cross-entropy loss, and logistic regression
- **Mathematical Formula**: Visual display of the logistic regression equation with sigmoid function
- **Dataset Insights**: Explore the Breast Cancer Wisconsin dataset (569 samples, 30 features)

## 🚀 Installation & Usage

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Quick Start
```bash
# Clone or download the repository
git clone https://github.com/srinipusuluri/ml_model_viz_logistic_regression.git
cd ml_model_viz_logistic_regression

# Install dependencies
pip install streamlit numpy pandas matplotlib plotly scikit-learn

# Run the application
streamlit run logistic_regression_viz.py
```

The app will open in your default web browser at `http://localhost:8501`

### Dependencies
- `streamlit` - Interactive web app framework
- `numpy` - Numerical computations
- `pandas` - Data manipulation
- `matplotlib` & `plotly` - Data visualization
- `scikit-learn` - Dataset and data preprocessing

## 📚 How It Works

### The Model
```latex
P(y=1|x) = \\frac{1}{1+e^{-(w_1x_1 + w_2x_2 + ... + w_{30}x_{30} + b)}}
```

Where:
- `P(y=1|x)` = Probability of malignant tumor (class 1)
- `x₁-x₃₀` = Tumor measurement features (mean radius, mean texture, etc.)
- `w₁-w₃₀` = Learned weights for each feature
- `b` = Bias term
- **Decision Rule**: If P > 0.5, predict malignant; otherwise, predict benign

### Training Process
1. **Data Loading**: Breast Cancer Wisconsin dataset (diagnostic measurements from biopsies)
2. **Preprocessing**: Train/validation/test split (60%/20%/20%) with feature standardization
3. **Gradient Descent**: Iterative parameter updates to minimize Binary Cross-Entropy loss
4. **Early Stopping**: Prevents overfitting by monitoring validation loss
5. **Evaluation**: Final performance assessment on held-out test set using classification metrics

### Visualization Updates
- Loss curves update every 10 epochs during training
- Scatter plots show prediction accuracy on validation data
- Real-time trace panel displays training progress

## 🎯 Learning Objectives

This tool is invaluable for:

- **Students**: Understand gradient descent mechanics through visualization
- **Educators**: Demonstrate machine learning concepts interactively
- **Practitioners**: Experiment with hyperparameters and their effects
- **Enthusiasts**: Explore real-world housing data and predictive modeling

### Educational Benefits
- Learn how sigmoid function converts linear combinations to probabilities
- See the impact of learning rate on convergence speed and stability
- Understand batch size effects on training dynamics for classification
- Visualize binary cross-entropy loss and probability predictions
- Interact with classification metrics (accuracy, precision, recall, F1-score)
- Explore the decision boundary concept through probability thresholds

## 🛠️ Customization

The code is well-documented and easily modifiable:
- Change datasets by replacing the `fetch_california_housing()` call
- Modify the regression model (add polynomial features, regularization)
- Adjust visualization styles or add new metrics
- Implement different optimization algorithms

## 📝 License

This project is open-source and available under the MIT License.

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve the educational value and functionality of this tool.

---

*Built with ❤️ for machine learning education and interactive learning experiences*
