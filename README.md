# GPT-2 Fine-Tuned Spam Detection System

A transfer learning project that fine-tunes OpenAI's GPT-2 (124M parameters) to classify SMS messages as **spam** or **not spam**, using the UCI SMS Spam Collection dataset.

---

## 📌 Project Overview

GPT-2 is a causal language model originally trained for text generation. This project repurposes it as a binary text classifier by attaching a custom linear output layer and selectively fine-tuning the model on labeled SMS data — without training the entire network from scratch.

---

## 📂 Dataset

- **Name:** SMS Spam Collection v.1
- **Source:** [HuggingFace – ucirvine/sms_spam](https://huggingface.co/datasets/ucirvine/sms_spam)
- **Size:** 5,574 English SMS messages
- **Labels:** `ham` (legitimate) / `spam`
- **Split:** 90% training / 10% validation

---

## 🧠 Model Architecture

| Component | Details |
|---|---|
| Base Model | GPT-2 Small (124M parameters) |
| Tokenizer | GPT-2 Tokenizer |
| Custom Layer | `nn.Linear(768, 2)` appended after the final hidden state |
| Classification Strategy | Last token hidden state passed to output layer |

### Why the last token?
GPT-2 is a left-to-right causal model, meaning context accumulates progressively. The final token's hidden state carries the most complete representation of the entire input — making it ideal for classification.

---

## ⚙️ Fine-Tuning Strategy

Rather than retraining all 124M parameters, a selective freezing approach was used:

- ✅ **Trainable:** Last attention block (`gpt2.h[-1]`) + custom output layer
- ❌ **Frozen:** All remaining GPT-2 layers

This dramatically reduces compute cost while preserving the language understanding built during pretraining.

---

## 🏋️ Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 2 |
| Batch Size | 8 |
| Optimizer | AdamW |
| Learning Rate | 5e-5 |
| Weight Decay | 0.1 |
| Loss Function | Cross Entropy |

---

## 📊 Evaluation

Model accuracy was measured separately on training and validation sets. A bar chart visualization compares both to check for overfitting.

Loss was tracked across training intervals and plotted as a curve to monitor convergence.

---

## 🧪 Sample Predictions

```
Last a chance to win 1 Lakh, call at 5676 now!         → Spam
How are you doing?                                      → Not Spam
Get home loan at low rates, click http://win/           → Spam
Dear candidate, this is the confirmation email          → Not Spam
```

---

## 🗂️ Project Structure

```
Fine_Tunned_Spam_Email.ipynb   # Main notebook with full pipeline
README.md                      # Project documentation
```

---

## 🛠️ Requirements

```bash
pip install transformers datasets torch matplotlib numpy
```

---

## 🚀 How to Run

1. Clone the repository or download the notebook.
2. Install the required dependencies listed above.
3. Open `Fine_Tunned_Spam_Email.ipynb` in Jupyter or Google Colab.
4. Run all cells sequentially from top to bottom.

---

## 📚 References

- [GPT-2 – Hugging Face](https://huggingface.co/gpt2)
- [SMS Spam Collection Dataset](https://huggingface.co/datasets/ucirvine/sms_spam)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)

---

## 👤 Author

Built as part of a hands-on NLP and transfer learning project exploring fine-tuning strategies for large language models.
