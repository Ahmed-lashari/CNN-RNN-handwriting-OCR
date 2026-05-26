# Handwritten Prescription Recognition using CNN + SimpleRNN

Deep learning pipeline for recognizing handwritten medicine names from prescription-style handwriting images.

---

# Project Flow

![Architecture](images/ann_arch.png)

## Stage 1 — CNN Autoencoder

A CNN autoencoder was trained on unlabeled IAM handwriting images to learn compressed visual handwriting features.

### Workflow

```text
Input Image → Encoder → Bottleneck Features → Decoder → Reconstructed Image
```

The decoder is discarded after training, while the encoder is saved and reused.

---

# Autoencoder Reconstruction

![Autoencoder Output](images/autoencoder_output.png)

The encoder compresses handwriting into feature representations, and the decoder reconstructs the original image from those learned features.

---

# Stage 2 — SimpleRNN Classifier

The pretrained encoder is frozen and connected to a SimpleRNN-based classifier.

### Final Pipeline

```text
Input Image
→ Frozen CNN Encoder
→ Reshape to Sequence
→ SimpleRNN
→ Dense Layer
→ Softmax Word Prediction
```

The model performs **whole-word classification** using softmax over the vocabulary classes.

---

# Training Curves

![Training Curves](images/training_curves.png)

Training and validation curves for:

- MSE loss
- MAE loss

during autoencoder training.

---

# Datasets Used

## IAM Handwriting Dataset

Used for:
- unlabeled encoder training
- labeled RNN training

Files:

```text
clean_ds/
├── cleaned_iam_unlabeled.csv
├── cleaned_iam_labeled.csv
```

---

## Medicine Dataset

Used for medicine-specific testing and fine-tuning.

File:

```text
clean_ds/
├── cleaned_medicines.csv
```

---

# Technologies

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Pillow
- Matplotlib

Hardware:
- Apple M2
- TensorFlow Metal GPU acceleration

---

# Results

| Metric | Result |
|---|---|
| Word Accuracy | ~29% |
| CER | High |

### Main Challenges

- Limited labeled data (~9k samples)
- ~1k unique word classes
- Highly inconsistent handwriting
- Whole-word classification complexity
- Frozen encoder constraints
- SimpleRNN limitations on long dependencies

---

# Repository Structure

```text
ANN/
├── autoencoder_models/
├── rnn_classifier_models/
├── clean_ds/
├── images/
├── AutoEncoder.ipynb
├── RNN.ipynb
└── readme.md
```

---

# Key Concepts Demonstrated

- CNN feature extraction
- Autoencoders
- Transfer learning
- Frozen encoders
- Sequential modeling
- RNN-based classification
- OCR fundamentals
- Deep learning training pipelines
