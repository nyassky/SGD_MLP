# SGD Implementation & Research

### Автор

**Вахитов Ранис** — студент 3 курса, СПбПУ Петра Великого, ИКНиК/ВШТИИ

### Реализация и исследование алгоритмов стохастического градиентного спуска в задачах обучения искусственных нейронных сетей

---

## О проекте

Реализация алгоритма SGD с нуля на NumPy и его сравнение со стандартной реализацией `torch.optim.SGD` на задаче идентификации языка текста.

Решается задача идентификации языка текста (Language Identification).  
  
**Датасет:** [Language Identification Dataset](https://www.kaggle.com/datasets/zarajamshaid/language-identification-datasst) — 22 000 текстов на 22 языках (по 1 000 на каждый язык).

Предобработка: Тексты очищаются, приводятся к нижнему регистру и векторизуются методом TF-IDF с ограничением словаря до 5000 наиболее значимых признаков. Целевые метки кодируются с помощью LabelEncoder.

---

## Результаты

| Оптимизатор | Momentum | Accuracy |
|---|---|---|
| CustomSGD | 0 | 0.4614 |
| CustomSGD | 0.9 | **0.9443** |
| torch.optim.SGD | 0 | 0.3302 |
| torch.optim.SGD | 0.9 | **0.9432** |

Собственная реализация воспроизводит поведение PyTorch с точностью до 0.2 процентного пункта.

---

## Архитектура модели

```
Вход: 5000   ← TF-IDF вектор
  ↓ Linear + ReLU
 256
  ↓ Linear + ReLU
 128
  ↓ Linear
  22          ← количество языков
```

Всего обучаемых параметров: **1 313 878**

---

## Реализация CustomSGD

Оптимизатор реализован без наследования от `torch.optim.Optimizer`, но с аналогичной структурой — `param_groups` и `state`. Математика обновления весов выполняется на NumPy.

**Базовый SGD:**
```
w = w - lr * grad
```

**SGD с momentum:**
```
v = mu * v + lr * grad
w = w - v
```

Использование идентично стандартному PyTorch оптимизатору:

```python

for X_batch, y_batch in train_loader:
    optimizer.zero_grad()
    output = model(X_batch)
    loss = criterion(output, y_batch)
    loss.backward()
    optimizer.step()
```

---

## Установка и запуск

```bash
# Клонировать репозиторий
git clone https://github.com/nyassky/SGD_MLP.git
cd SGD_MLP

# Создать виртуальное окружение
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Установить зависимости
pip install torch numpy pandas scikit-learn matplotlib jupyter
```

Скачать датасет с [Kaggle](https://www.kaggle.com/datasets/zarajamshaid/language-identification-datasst) и положить `dataset.csv` в корень проекта.


---

## Стек

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E)

---

