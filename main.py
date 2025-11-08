import cv2
import numpy as np
import customtkinter as ctk
from tkinter import filedialog
import matplotlib.pyplot as plt

img_rgb = None

# ----------------------- Functions ---------------------------

def load_image():
    global img_rgb
    file_path = filedialog.askopenfilename(filetypes=[("Image Files","*.jpg *.jpeg *.png *.bmp")])
    if file_path:
        img = cv2.imread(file_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.figure("Loaded Image")
        plt.imshow(img_rgb)
        plt.title("Loaded Image")
        plt.axis("off")
        plt.show()

def show(img, title):
    plt.figure(title)
    plt.imshow(img)
    plt.title(title)
    plt.axis("off")
    plt.show()

# ------------------ Filters ------------------

def avg_filter():
    if img_rgb is None: return
    kernel = np.ones((5,5), np.float32)/25
    res = cv2.filter2D(img_rgb, -1, kernel)
    show(res, "Average Filter Output")

def gaussian_filter():
    if img_rgb is None: return
    res = cv2.GaussianBlur(img_rgb, (7,7), 1.5)
    show(res, "Gaussian Filter Output")

def median_filter():
    if img_rgb is None: return
    # Apply median filter separately on each color channel
    res = cv2.medianBlur(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), 5)
    res = cv2.cvtColor(res, cv2.COLOR_BGR2RGB)
    show(res, "Median Filter Output")

def laplacian_filter():
    if img_rgb is None: return
    lap = cv2.Laplacian(img_rgb, cv2.CV_64F)
    lap = np.uint8(np.abs(lap))
    sharp = cv2.subtract(img_rgb, lap)
    show(sharp, "Laplacian Sharpen Output")

def high_boost():
    if img_rgb is None: return
    blur = cv2.GaussianBlur(img_rgb, (7,7), 2)
    mask = cv2.subtract(img_rgb, blur)
    k = 1.5
    res = cv2.addWeighted(img_rgb, 1.0, mask, k, 0)
    show(res, "High-Boost Sharpen Output")


# ----------------------- Modern UI Config ---------------------------

ctk.set_appearance_mode("dark")  # dark / light / system
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("Modern DIP GUI – Color Filters")
app.geometry("430x480")

title = ctk.CTkLabel(app, text="Digital Image Processing",
                     font=("Poppins", 20, "bold"))
title.pack(pady=15)

btn_load = ctk.CTkButton(app, text="📂 Load Image", width=260, command=load_image)
btn_load.pack(pady=10)

btn_avg = ctk.CTkButton(app, text="🧊 Average Filter", width=260, command=avg_filter)
btn_avg.pack(pady=6)

btn_gauss = ctk.CTkButton(app, text="🌫 Gaussian Filter", width=260, command=gaussian_filter)
btn_gauss.pack(pady=6)

# 💠 New Button for Median Filter
btn_median = ctk.CTkButton(app, text="💠 Median Filter", width=260, command=median_filter)
btn_median.pack(pady=6)

btn_lap = ctk.CTkButton(app, text="⚡ Laplacian Sharpen", width=260, command=laplacian_filter)
btn_lap.pack(pady=6)

btn_highboost = ctk.CTkButton(app, text="🔥 High-Boost Sharpen", width=260, command=high_boost)
btn_highboost.pack(pady=6)

btn_exit = ctk.CTkButton(app, text="❌ Exit", width=260, fg_color="#b30000", hover_color="#ff0000",
                         command=app.destroy)
btn_exit.pack(pady=15)

app.mainloop()
