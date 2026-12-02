# Voice Emotion Recognition from Audio Clips

Classifies the emotional tone of speech into **angry, happy, sad, neutral**
using MFCC features and a Convolutional Neural Network (CNN).

## Problem Statement
Call centres and support teams need to detect customer emotion from voice
to prioritise escalations and improve service quality.

## Approach
1. Load audio clips and standardise length and sample rate
2. Extract **MFCC features** with Librosa
3. Train a **CNN** (TensorFlow/Keras) on the MFCC feature maps
4. Evaluate with accuracy, precision, recall, F1-score, confusion matrix

## Dataset
[Name of dataset + link]. Mention how classes were mapped to the 4 emotions.

## Tech Stack
Python, Librosa, NumPy, Pandas, TensorFlow/Keras, Scikit-learn, Matplotlib

## Results
| Metric | Value |
|---|---|
| Accuracy | [your real result] |
| F1-score (macro) | [your real result] |

(Add the confusion matrix image here.)

## How to Run
pip install -r requirements.txt
python src/extract_features.py
python src/train.py
python src/predict.py --file sample.wav

## Future Improvements
Data augmentation (noise, pitch shift), LSTM/CRNN models, real-time prediction, web demo.

## Author
Aditya Dixit | CDAC PG-DBDA
