import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import matplotlib.pyplot as plt

# Load model đã huấn luyện
MODEL_PATH = 'fruits_cnn_trained.h5'
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"❌ Không thể load model: {str(e)}")
    st.info("💡 Hãy chạy train.ipynb để tạo file model trước.")
    st.stop()

# Lấy class_names từ train.ipynb (cập nhật nếu khác)
class_names = ['Táo', 'Chuối', 'Nho', 'Xoài', 'Dâu']

def preprocess_image(image):
    """
    Tiền xử lý ảnh RGB cho mô hình 100x100x3:
    - Resize về 100x100
    - Đảm bảo 3 kênh màu
    - Chuẩn hóa về [0,1]
    """
    image = image.convert('RGB')
    image = image.resize((100, 100))
    image_array = np.array(image) / 255.0
    image_array = image_array.reshape(1, 100, 100, 3)
    return image_array, image

st.title("🍎 Ứng dụng Phân loại Trái cây bằng CNN")
st.write("Tải lên một hình ảnh màu (RGB) để kiểm tra dự đoán của mô hình đã huấn luyện.")

uploaded_file = st.file_uploader("Chọn một tệp hình ảnh", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)
    with col1:
        st.write("### 🖼️ Hình ảnh Gốc:")
        st.image(image, caption="Hình ảnh được tải lên", use_container_width=True)

    preprocessed_image, processed_image = preprocess_image(image)

    with col2:
        st.write("### ⚡ Ảnh Đã xử lý (100x100 RGB):")
        st.image(processed_image, caption="Hình ảnh đã xử lý", use_container_width=True)

    prediction = model.predict(preprocessed_image)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)

    st.write("### 🎯 Dự đoán:")
    st.write(f"Mô hình dự đoán đây là: **{class_names[predicted_class]}**")
    st.write(f"Độ tin cậy: **{confidence:.2%}**")

    st.write("### 📊 Xác suất Dự đoán:")
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(class_names)), prediction[0],
                  color=['green' if i == predicted_class else 'skyblue' for i in range(len(class_names))])
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylabel("Xác suất")
    ax.set_title("Xác suất các Lớp")
    ax.set_ylim(0, 1)
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.1%}', ha='center', va='bottom')
    plt.tight_layout()
    st.pyplot(fig)