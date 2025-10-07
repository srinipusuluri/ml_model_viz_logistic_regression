import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import time

st.title("Interactive Logistic Regression Trainer 🧠")

# Sidebar for explanations
st.sidebar.header("Concept Explanations")
st.sidebar.markdown("""
### What is Happening?
- **Gradient Descent**: An optimization algorithm used to minimize the loss function by iteratively adjusting the model's parameters.
- **Logistic Regression**: Uses sigmoid function to map linear combination of features to probability between 0 and 1. Ideal for binary classification.
- **Binary Cross-Entropy Loss**: Measures how well predicted probabilities match actual binary labels (0 or 1). We're minimizing this.
- **Training Process**: The model learns from training data, using validation to prevent overfitting, and testing to evaluate final performance on unseen data.
- **Convergence**: The algorithm reaches the optimum when loss stops decreasing significantly.
""")

# Show the equation
st.sidebar.subheader("Logistic Regression Equation")
st.sidebar.latex("P(y=1|x) = \\frac{1}{1+e^{-(w_1x_1 + w_2x_2 + ... + w_{30}x_{30} + b)}}")
st.sidebar.write("Uses sigmoid function to convert linear combination to probability. Predicts 1 (malignant) if P > 0.5, else 0 (benign).")

# Load Breast Cancer dataset
st.header("1. Data Loading")
breast_cancer = load_breast_cancer()
X, y = breast_cancer.data, breast_cancer.target
feature_names = list(breast_cancer.feature_names) + ['Target']

st.write("**Dataset Source:** Breast Cancer Wisconsin Dataset from scikit-learn (load_breast_cancer).")
st.write("[Dataset Link & Details](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-wisconsin-diagnostic-dataset)")
st.write("Contains diagnostic measurements from breast cancer biopsies. Target (y) is 0 (benign) or 1 (malignant).")
st.write(f"Dataset has {X.shape[0]} samples, {X.shape[1]} features.")
st.write("Features:", ', '.join(breast_cancer.feature_names))

st.write("First 5 samples:")
df = pd.DataFrame(X[:5], columns=breast_cancer.feature_names)
df['Target'] = y[:5]
df['Target'] = df['Target'].map({0: 'Benign', 1: 'Malignant'})
st.dataframe(df)

# Split data into train, validation, test sets
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

# Standardize features for better gradient descent convergence
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

st.write(f"Train set: {len(X_train)} samples")
st.write(f"Validation set: {len(X_val)} samples")
st.write(f"Test set: {len(X_test)} samples")

# Save original X for slider ranges and display
X_orig = X.copy()
X_temp_orig, X_test_orig, y_temp_orig, y_test_orig = train_test_split(X_orig, y, test_size=0.2, random_state=42)
X_train_orig, X_val_orig, y_train_orig, y_val_orig = train_test_split(X_temp_orig, y_temp_orig, test_size=0.25, random_state=42)

# Show sample raw data from each set
st.subheader("Sample Raw Data (Original Scale)")
col1, col2, col3 = st.columns(3)
with col1:
    st.write("Training Set Sample:")
    df_train = pd.DataFrame(X_train_orig[:3], columns=breast_cancer.feature_names)
    df_train['Target'] = y_train_orig[:3]
    df_train['Target'] = df_train['Target'].map({0: 'Benign', 1: 'Malignant'})
    st.dataframe(df_train)
with col2:
    st.write("Validation Set Sample:")
    df_val = pd.DataFrame(X_val_orig[:3], columns=breast_cancer.feature_names)
    df_val['Target'] = y_val_orig[:3]
    df_val['Target'] = df_val['Target'].map({0: 'Benign', 1: 'Malignant'})
    st.dataframe(df_val)
with col3:
    st.write("Test Set Sample:")
    df_test = pd.DataFrame(X_test_orig[:3], columns=breast_cancer.feature_names)
    df_test['Target'] = y_test_orig[:3]
    df_test['Target'] = df_test['Target'].map({0: 'Benign', 1: 'Malignant'})
    st.dataframe(df_test)

# Hyperparameters
st.header("2. Parameters")
st.markdown("**Learning Rate**: Step size for updating model weights. High values converge faster but may oscillate; low values are stable but slower. Default 0.01.")
_lr = st.slider("Learning Rate", 0.00001, 0.1, 0.01, step=0.00001)
st.markdown("**Max Epochs**: Maximum number of complete passes through training data. Training may stop early if validation loss doesn't improve. Default 1000.")
_max_epochs = st.slider("Max Epochs", 10, 2000, 1000, step=50)
st.markdown("**Batch Size**: Number of samples per mini-batch. Set to full training set size for full batch GD. Default 128 (mini-batch).")
_batch_size = st.slider("Batch Size", 1, len(X_train), 128, step=1)
st.markdown("**Early Stop Patience**: Stop training if validation loss doesn't improve for this many epochs. 0 disables. Default 20.")
_early_stop_patience = st.slider("Early Stop Patience", 0, 100, 20, step=5)
pause_training = st.button("Pause/Resume Training")

n_features = X.shape[1]

# Initialize parameters
w = np.zeros(n_features)
b = 0.0
train_losses = []
val_losses = []
best_val_loss = float('inf')
patience_counter = 0

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Binary cross-entropy loss
def binary_cross_entropy(y_true, y_pred_prob):
    epsilon = 1e-15
    y_pred_prob = np.clip(y_pred_prob, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred_prob) + (1 - y_true) * np.log(1 - y_pred_prob))

# Display placeholders
st.header("3. Live Training Visualization")
progress_placeholder = st.empty()
scatter_placeholder = st.empty()
trace_panel = st.expander("Trace Panel (Detailed Debug Info)", expanded=True)

# Training loop
epoch = 0
running = True
while epoch < _max_epochs and running and patience_counter < _early_stop_patience:
    if pause_training and epoch > 0:
        running = False
        st.write("Training Paused. Click 'Pause/Resume Training' to continue.")
        break

    # Shuffle training data for mini-batch
    indices = np.random.permutation(len(X_train))
    X_train_shuffled = X_train[indices]
    y_train_shuffled = y_train[indices]

    # Mini-batch processing
    for i in range(0, len(X_train), _batch_size):
        X_batch = X_train_shuffled[i:i+_batch_size]
        y_batch = y_train_shuffled[i:i+_batch_size]

        # Compute predictions (probabilities)
        z_batch = X_batch @ w + b
        y_pred_prob_batch = sigmoid(z_batch)

        # Compute gradients for batch
        dz = y_pred_prob_batch - y_batch
        dw = (1 / len(X_batch)) * X_batch.T @ dz
        db = (1 / len(X_batch)) * np.sum(dz)

        # Update parameters
        w -= _lr * dw
        b -= _lr * db

    # After epoch, compute full training and validation loss
    z_train = X_train @ w + b
    y_train_pred_prob = sigmoid(z_train)
    train_loss = binary_cross_entropy(y_train, y_train_pred_prob)
    train_losses.append(train_loss)

    z_val = X_val @ w + b
    y_val_pred_prob = sigmoid(z_val)
    val_loss = binary_cross_entropy(y_val, y_val_pred_prob)
    val_losses.append(val_loss)

    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
    else:
        patience_counter += 1

    # Update trace panel with simple epoch summary
    with trace_panel:
        st.write(".4f")

    epoch += 1

    # Update plots every 10 epochs
    if epoch % 10 == 0 or epoch == _max_epochs:
        # Loss curve
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(1, epoch+1)), y=train_losses, mode='lines+markers', name='Training Loss'))
        fig.add_trace(go.Scatter(x=list(range(1, epoch+1)), y=val_losses, mode='lines+markers', name='Validation Loss'))
        fig.update_layout(title=f'Loss Curve (Binary Cross-Entropy) Over Epochs - Epoch {epoch}', xaxis_title='Epoch', yaxis_title='Loss')
        if len(val_losses) > 1 and max(val_losses) - min(val_losses) > 0:
            fig.add_hline(y=best_val_loss, line_dash="dash", line_color="red", annotation_text="Best Val Loss")
        progress_placeholder.plotly_chart(fig)

        # Scatter plot of actual vs predicted probabilities
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=y_val, y=y_val_pred_prob, mode='markers', name='Predictions',
                                  marker=dict(color=['red' if pred > 0.5 else 'blue' for pred in (y_val_pred_prob > 0.5)])))
        fig2.add_hline(y=0.5, line_dash="dash", line_color="green", annotation_text="Decision Threshold")
        fig2.update_layout(title=f'Validation Set: Actual Label vs Predicted Probability - Epoch {epoch}',
                           xaxis_title='Actual Label (0=Benign, 1=Malignant)',
                           yaxis_title='Predicted Probability')
        scatter_placeholder.plotly_chart(fig2)

    time.sleep(0.01)

# Stopped early?
stopped_reason = ""
if patience_counter >= _early_stop_patience and _early_stop_patience > 0:
    stopped_reason = f" (Stopped early due to no validation loss improvement for {_early_stop_patience} epochs)"
elif epoch >= _max_epochs:
    stopped_reason = " (Reached max epochs)"
else:
    stopped_reason = " (User paused)"

# Final evaluation on test set
z_test = X_test @ w + b
y_test_pred_prob = sigmoid(z_test)
y_test_pred_class = (y_test_pred_prob > 0.5).astype(int)
test_loss = binary_cross_entropy(y_test, y_test_pred_prob)

st.header("4. Final Results")
st.success(f"Training Complete{stopped_reason}!")
st.write(".4f")
for i, wi in enumerate(w):
    st.write(".4f")
st.write(".4f")
st.write(".4f")
st.write(".4f")

# Classification metrics
st.subheader("Test Set Classification Metrics")
cm = confusion_matrix(y_test, y_test_pred_class)
st.write("Confusion Matrix:")
st.write(cm)

# Classification report
report = classification_report(y_test, y_test_pred_class, target_names=['Benign', 'Malignant'], output_dict=True)
st.write("Classification Report:")
st.dataframe(pd.DataFrame(report).transpose())

st.header("5. Single Tumor Classification")
st.write("Adjust the feature values in the sidebar to classify a tumor, or enter values below.")
st.sidebar.subheader("Predict Tumor Type")

# Main page input form
st.subheader("Enter Tumor Measurements for Classification")
col1, col2 = st.columns(2)
user_inputs = []
with col1:
    for i in range(15):
        feat = breast_cancer.feature_names[i]
        min_val = float(X[:, i].min())
        max_val = float(X[:, i].max())
        default = float(X[:, i].mean())
        val = st.number_input(f"{feat}", min_value=min_val, max_value=max_val, value=default, step=0.001, key=f"main_{i}")
        user_inputs.append(val)
with col2:
    for i in range(15, 30):
        feat = breast_cancer.feature_names[i]
        min_val = float(X[:, i].min())
        max_val = float(X[:, i].max())
        default = float(X[:, i].mean())
        val = st.number_input(f"{feat}", min_value=min_val, max_value=max_val, value=default, step=0.001, key=f"main_{i}")
        user_inputs.append(val)

# Prediction button and output
if st.button("Classify Tumor"):
    user_X_main = np.array(user_inputs).reshape(1, -1)
    user_X_main_scaled = scaler.transform(user_X_main)
    z_main = user_X_main_scaled @ w + b
    main_pred_prob = sigmoid(z_main)[0]
    main_pred_class = 'Malignant' if main_pred_prob > 0.5 else 'Benign'
    st.success(f"**Predicted Class: {main_pred_class}**")
    st.write(".3f")

inputs = []
for i, feat in enumerate(breast_cancer.feature_names):
    min_val = float(X[:, i].min())
    max_val = float(X[:, i].max())
    default = float(X[:, i].mean())
    val = st.sidebar.slider(f"{feat}", min_val, max_val, default, step=0.01, key=f"pred_{i}")
    inputs.append(val)

user_X = np.array(inputs).reshape(1, -1)
user_X_scaled = scaler.transform(user_X)
z_pred = user_X_scaled @ w + b
pred_prob = sigmoid(z_pred)[0]
pred_class = 'Malignant' if pred_prob > 0.5 else 'Benign'
st.sidebar.write(f"**Predicted Class: {pred_class}**")
st.sidebar.write(".3f")
st.sidebar.write("**Probability Interpretation:**")
st.sidebar.write("- > 0.5: Classified as Malignant")
st.sidebar.write("- ≤ 0.5: Classified as Benign")
