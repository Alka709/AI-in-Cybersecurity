# Deepfake Face Detection: ML vs DL vs XAI

AI in Cybersecurity capstone project. Detects real vs. AI-generated face images using classical machine learning, deep learning and explainable AI, and compares them.

## Results (held-out test set)

| Model | Accuracy | Fake Recall | F1 (Fake) | ROC-AUC |
|---|---|---|---|---|
| SVM (RBF), ML | 87.17% | 0.9048 | 0.8845 | 0.9446 |
| EfficientNetB3, DL | 93.42% | 0.9356 | 0.9374 | 0.9820 |
| **ResNet50, DL** | **95.75%** | **0.9760** | **0.9603** | **0.9918** |

ResNet50 is the best detector, missing only 25 of 1,040 fake images. The SVM is the least accurate but can be explained with SHAP and LIME.

## Repository contents

| File | Description |
|---|---|
| `ml.ipynb` | Preprocessing, HOG/LBP/HSV features, PCA, and SVM / Random Forest / Extra Trees. Saves the best model. |
| `dl.ipynb` | EfficientNetB3 and ResNet50 transfer learning with two-stage fine-tuning and group-aware split. |
| `XAI.ipynb` | SHAP (KernelExplainer) and LIME explanations for the saved SVM. |
| `Capstone_ALKA.pdf` | Full project report with comparative study. |

## Dataset

[Deepfake Face Images](https://www.kaggle.com/datasets/kshitizbhargava/deepfake-face-images) (Kaggle). 12,890 images (7,000 Fake, 5,890 Real); 12,886 remain after removing duplicates.

## How to run

1. Open the notebooks in Google Colab or Kaggle. `dl.ipynb` needs a GPU.
2. Provide a Kaggle API token so `kagglehub` can download the dataset.
3. Run `ml.ipynb` first. It produces `classifier.pkl`, `scaler.pkl`, `pca.pkl` and `config.json`.
4. Upload those four files when `XAI.ipynb` prompts for them.
5. `dl.ipynb` is independent and can be run at any time.

**Main libraries:** scikit-learn, scikit-image, OpenCV, MediaPipe, TensorFlow/Keras 2.21, SHAP, LIME, pandas, matplotlib.



