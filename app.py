# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 00:56:30 2026

@author: lolod
"""

from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
from skimage.feature import local_binary_pattern


MODEL_FILE = Path(__file__).parent / "fruit_svm_model.joblib"

FRUIT_NAMES = {
    "banana": "香蕉",
    "strawberry": "草莓",
    "papaya": "木瓜",
}

RIPENESS_NAMES = {
    "unripe": "未成熟",
    "ripe": "成熟",
    "overripe": "過熟",
}


@st.cache_resource
def load_model():
    saved = joblib.load(MODEL_FILE)
    return saved["model"]


def extract_features(image_bytes):
    """使用與訓練程式相同的步驟擷取 HSV 和 LBP 特徵。"""
    image_data = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("無法讀取這張圖片，請試試 JPG 或 PNG。")

    image = cv2.resize(image, (128, 128))

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    color_features = []

    for channel_index in range(3):
        histogram = cv2.calcHist(
            [hsv], [channel_index], None, [8], [0, 256]
        )
        histogram = cv2.normalize(histogram, histogram).flatten()
        color_features.extend(histogram)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")

    texture_histogram, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(11),
        range=(0, 10)
    )
    texture_histogram = texture_histogram.astype("float32")
    texture_histogram /= texture_histogram.sum() + 1e-7

    return np.concatenate([
        np.array(color_features, dtype="float32"),
        texture_histogram
    ])


st.title("水果成熟度辨識")
st.write("上傳一張香蕉、草莓或木瓜照片，查看模型的預測結果。")

uploaded_file = st.file_uploader(
    "選擇水果照片",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    st.image(image_bytes, caption="上傳的照片", width=350)

    try:
        model = load_model()
        features = extract_features(image_bytes).reshape(1, -1)

        predicted_class = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        fruit, ripeness = predicted_class.split("_", 1)
        result = f"{FRUIT_NAMES[fruit]}・{RIPENESS_NAMES[ripeness]}"

        st.subheader(f"預測結果：{result}")
        st.write(
            f"此類別的模型估計機率："
            f"{float(np.max(probabilities)):.1%}"
        )

        probability_chart = {
            class_name: float(probability)
            for class_name, probability
            in zip(model.classes_, probabilities)
        }

        st.write("九種類別的預測機率")
        st.bar_chart(probability_chart)

    except Exception as error:
        st.error(f"辨識時發生問題：{error}")