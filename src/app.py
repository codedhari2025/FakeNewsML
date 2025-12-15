import tkinter as tk
from tkinter import messagebox
import pickle

# -----------------------------
# Load Model & Vectorizer
# -----------------------------
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

# -----------------------------
# Prediction Function
# -----------------------------
def predict_news(text):
    text = text.lower()
    text = ''.join([c if c.isalpha() or c.isspace() else ' ' for c in text])
    text = ' '.join(text.split())
    vect = vectorizer.transform([text])
    result = model.predict(vect)[0]
    return "Real News 🟢" if result == 1 else "Fake News 🔴"

# -----------------------------
# GUI
# -----------------------------
def check_news():
    news_text = text_input.get("1.0", tk.END).strip()
    if not news_text:
        messagebox.showwarning("Input Error", "Please enter some news text.")
        return
    result = predict_news(news_text)
    result_label.config(text=result, fg="green" if "Real" in result else "red")

# Window setup
root = tk.Tk()
root.title("Fake News Detector")
root.geometry("500x400")
root.resizable(False, False)
root.configure(bg="#f0f0f0")

# Widgets
tk.Label(root, text="Enter News Text:", font=("Helvetica", 12, "bold"), bg="#f0f0f0").pack(pady=10)
text_input = tk.Text(root, height=8, width=50, wrap="word", font=("Arial", 10))
text_input.pack(pady=5)
tk.Button(root, text="Check News", font=("Helvetica", 12), command=check_news, bg="#007acc", fg="white", padx=10, pady=5).pack(pady=10)
result_label = tk.Label(root, text="", font=("Helvetica", 14, "bold"), bg="#f0f0f0")
result_label.pack(pady=20)

# Run app
root.mainloop()
