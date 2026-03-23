# 1: Data Validation

def validate_data(data):
    invalid_entries = []
    for entry in data:
        age = entry.get("age")
        if not isinstance(age, int):
            invalid_entries.append(entry)
    return invalid_entries


data = [{"name": "Alice", "age": 30}, {"name": "Bob", "age": "25"}]
print(validate_data(data))


#2: Logging Decorator
import time
import functools

def log_execution_time(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"{func.__name__} took {end - start:.4f} sec")
        return result
    return wrapper


@log_execution_time
def calculate_sum(n):
    return sum(range(1, n + 1))


print(calculate_sum(100000))


# 3: Missing Values

import pandas as pd

df = pd.DataFrame({
    "income": [30000, 45000, None, 50000, 200000, None, 40000]
})

skewness = df["income"].skew()

if abs(skewness) <= 0.5:
    fill_value = df["income"].median()
else:
    fill_value = df["income"].mode()[0]

df["income"] = df["income"].fillna(fill_value)

print(df)


#  4: Text Preprocessing

import re

df = pd.DataFrame({
    "text": ["Hello! World@", "Python is GREAT#", "Data Science 101!"]
})

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    tokens = text.split()
    return tokens

df["tokens"] = df["text"].apply(preprocess)

print(df)



# Scenario 5/6: Weighted Accuracy
import numpy as np

def weighted_accuracy(y_true, y_pred, weights={0:1, 1:2}):

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    weighted_correct = 0
    weighted_total = 0

    for cls, weight in weights.items():

        mask = (y_true == cls)

        correct = np.sum(y_pred[mask] == cls)

        weighted_correct += weight * correct
        weighted_total += weight * np.sum(mask)

    return weighted_correct / weighted_total


y_true = [0, 0, 1, 1, 1]
y_pred = [0, 1, 1, 0, 1]

print("Weighted Accuracy:", weighted_accuracy(y_true, y_pred))


# 7: Image Augmentation
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=20,
    horizontal_flip=True,
    zoom_range=0.2
)

print("Image augmentation ready")


# 8: EarlyStopping Callback


from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

print("Callback ready")


# 9: Gemini JSON Response
import json

def fake_gemini():
    return '{"benefits": ["Easy", "Libraries", "Fast"]}'


text = fake_gemini()

try:
    data = json.loads(text)
except:
    data = {"response": text}

print(data)



#  10: Summarization
def summarize(text):

    words = text.split()

    if len(words) > 50:
        text = " ".join(words[:50])

        if "." in text:
            text = text[:text.rfind(".")+1]

    return text


article = "Python is very useful for data science. It has many libraries. It is easy to learn. It supports AI ML."

print(summarize(article))
