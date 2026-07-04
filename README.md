# SGD Implementation & Research
### Author
**Ranis Vakhitov** — 3rd-year student, Peter the Great St. Petersburg Polytechnic University (SPbPU)

### Implementation and Study of Stochastic Gradient Descent Algorithms for Training Artificial Neural Networks
---

## About the Project

A from-scratch implementation of the SGD algorithm in NumPy, compared against the standard `torch.optim.SGD` implementation on a text language identification task.

The task being solved is Language Identification.

**Dataset:** [Language Identification Dataset](https://www.kaggle.com/datasets/zarajamshaid/language-identification-datasst) — 22,000 texts across 22 languages (1,000 per language).

**Preprocessing:** Texts are cleaned, lowercased, and vectorized using TF-IDF with the vocabulary limited to the 5,000 most significant features. Target labels are encoded using `LabelEncoder`.

---

## Results

| Optimizer | Momentum | Accuracy |
|---|---|---|
| CustomSGD | 0 | 0.4614 |
| CustomSGD | 0.9 | **0.9443** |
| torch.optim.SGD | 0 | 0.3302 |
| torch.optim.SGD | 0.9 | **0.9432** |

The custom implementation reproduces PyTorch's behavior within 0.2 percentage points.

---

## Model Architecture

```
Input: 5000   ← TF-IDF vector
  ↓ Linear + ReLU
 256
  ↓ Linear + ReLU
 128
  ↓ Linear
  22          ← number of languages
```

Total trainable parameters: **1,313,878**

---

## CustomSGD Implementation

The optimizer is implemented without inheriting from `torch.optim.Optimizer`, but follows a similar structure — `param_groups` and `state`. Weight update math is performed in NumPy.

**Basic SGD:**
```
w = w - lr * grad
```

**SGD with momentum:**
```
v = mu * v + lr * grad
w = w - v
```

Usage is identical to a standard PyTorch optimizer:
```python
for X_batch, y_batch in train_loader:
    optimizer.zero_grad()
    output = model(X_batch)
    loss = criterion(output, y_batch)
    loss.backward()
    optimizer.step()
```

---

## Installation & Usage

```bash
# Clone the repository
git clone https://github.com/nyassky/SGD-MLP.git
cd SGD-MLP

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install torch numpy pandas scikit-learn matplotlib jupyter
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/zarajamshaid/language-identification-datasst) and place `dataset.csv` in the project root.

---

## Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E)
