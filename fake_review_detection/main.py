import pandas as pd
import re
import tkinter as tk
from tkinter import scrolledtext, messagebox
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Nạp dữ liệu
try:
    df = pd.read_csv('train.csv')
except FileNotFoundError:
    exit()

# 2. Làm sạch
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['comment_clean'] = df['comment'].apply(clean_text)

# 3. Training
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 3))
X = vectorizer.fit_transform(df['comment_clean'])
y = df['label']

model = LinearSVC(class_weight='balanced', random_state=42)
model.fit(X, y)


# ==========================================
# PHẦN 2: GIAO DIỆN CỬA SỔ (GUI)
# ==========================================

def on_check_click():
    # 1. Lấy toàn bộ văn bản từ ô nhập (từ dòng 1.0 đến cuối)
    raw_text = text_input.get("1.0", tk.END).strip()
    
    if not raw_text:
        messagebox.showwarning("Cảnh báo", "Bạn chưa nhập nội dung!")
        return

    # 2. Dự đoán
    cleaned_text = clean_text(raw_text)
    vec = vectorizer.transform([cleaned_text])
    pred = model.predict(vec)[0]
    
    # 3. Hiển thị kết quả
    if pred == 1:
        result_label.config(text="KẾT QUẢ: FAKE (Bình luận ảo)", fg="red")
        messagebox.showinfo("Kết quả", "Cảnh báo: Đây có thể là Fake Review!")
    else:
        result_label.config(text="KẾT QUẢ: REAL (Người thật)", fg="green")
        messagebox.showinfo("Kết quả", "Đây là bình luận tự nhiên.")

# --- Thiết lập cửa sổ ---
window = tk.Tk()
window.title("Hệ thống phát hiện Fake Review")
window.geometry("600x500")

# Tiêu đề
lbl_instruction = tk.Label(window, text="Nhập bình luận vào bên dưới (Hỗ trợ nhiều dòng):", font=("Arial", 12, "bold"))
lbl_instruction.pack(pady=10)

# Ô nhập liệu lớn (ScrolledText)
text_input = scrolledtext.ScrolledText(window, width=70, height=15, font=("Arial", 10))
text_input.pack(pady=10)

# Nút kiểm tra
btn_check = tk.Button(window, text="KIỂM TRA NGAY", command=on_check_click, bg="blue", fg="white", font=("Arial", 11, "bold"), height=2, width=20)
btn_check.pack(pady=10)

# Nhãn kết quả
result_label = tk.Label(window, text="...", font=("Arial", 14, "bold"))
result_label.pack(pady=10)

# Chạy cửa sổ
window.mainloop()