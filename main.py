
import tkinter as tk
from tkinter import filedialog, messagebox, colorchooser
from PIL import Image, ImageDraw
import joblib
import os
import cv2
import numpy as np
from skimage.feature import hog


# ==================================================
# LOAD TRAINED MODEL
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "character_model.pkl")

try:
    model_data = joblib.load(MODEL_PATH)

    model = model_data["model"]
    classes = model_data["classes"]

    print("Model loaded successfully!")
    print("Model type:", type(model))
    print("Available classes:", classes)

except Exception as error:
    messagebox.showerror(
        "Model Loading Error",
        f"Unable to load model:\n{error}"
    )
    raise SystemExit


# ==================================================
# CONFIGURATION
# ==================================================

WINDOW_BG = "#101827"
CARD_BG = "#1B293B"
SECONDARY_BG = "#26364B"

ACCENT = "#38BDF8"
TEXT_COLOR = "#F1F5F9"
MUTED_TEXT = "#94A3B8"

CANVAS_WIDTH = 680
CANVAS_HEIGHT = 300

DEFAULT_BRUSH = 12


# ==================================================
# ROOT WINDOW
# ==================================================

root = tk.Tk()

root.title("Character Studio | Handwriting Recognition")
root.configure(bg=WINDOW_BG)
root.resizable(False, False)

screen_w = root.winfo_screenwidth()
screen_h = root.winfo_screenheight()

win_w = 1000
win_h = min(820, screen_h - 90)

pos_x = (screen_w - win_w) // 2
pos_y = max(0, (screen_h - win_h) // 2 - 20)

root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")


# ==================================================
# VARIABLES
# ==================================================

current_color = "#000000"
brush_size = DEFAULT_BRUSH

last_x = None
last_y = None

image = Image.new(
    "RGB",
    (CANVAS_WIDTH, CANVAS_HEIGHT),
    "white"
)

image_draw = ImageDraw.Draw(image)


# ==================================================
# PREPROCESSING
# Same preprocessing used during model training
# ==================================================

def preprocess_image(pil_image):

    img = np.array(pil_image.convert("L"))

    # Otsu thresholding
    _, binary = cv2.threshold(
        img,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Find character boundaries
    coords = cv2.findNonZero(binary)

    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)

    # Crop character
    cropped = binary[y:y+h, x:x+w]

    # Preserve aspect ratio
    scale = 20.0 / max(w, h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # Create 28x28 black canvas
    processed = np.zeros(
        (28, 28),
        dtype=np.uint8
    )

    # Center character
    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    processed[
        y_offset:y_offset+new_h,
        x_offset:x_offset+new_w
    ] = resized

    return processed


# ==================================================
# HOG FEATURE EXTRACTION
# ==================================================

def extract_hog_features(img):

    features = hog(
        img,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2)
    )

    return features.reshape(1, -1)


# ==================================================
# TOP-3 PREDICTIONS
# ==================================================

def get_top3(features):

    try:

        if hasattr(model, "predict_proba"):

            probs = model.predict_proba(features)[0]

            top_idx = np.argsort(probs)[::-1][:3]

            return [
                (str(classes[i]), float(probs[i]) * 100)
                for i in top_idx
            ]

    except Exception as error:

        print("Top-3 not available:", error)

    return None


# ==================================================
# RESET PREDICTION DISPLAY
# ==================================================

def reset_prediction():

    result_label.config(
        text="?",
        fg=MUTED_TEXT
    )

    prediction_info.config(
        text="Draw a character and click Predict",
        fg=MUTED_TEXT
    )


# ==================================================
# PREDICTION FUNCTION
# ==================================================

def predict_character(event=None):

    print("\n------------------------------")
    print("Predict button clicked!")

    try:

        status_label.config(
            text="Processing image...",
            fg=ACCENT
        )

        root.update_idletasks()

        # Step 1: Preprocess image
        processed_image = preprocess_image(image)

        if processed_image is None:

            reset_prediction()

            status_label.config(
                text="Please draw a character first!",
                fg="#F87171"
            )

            print("Empty canvas detected.")

            return

        print("Preprocessing successful!")
        print("Processed image shape:", processed_image.shape)

        # Step 2: Extract HOG features
        features = extract_hog_features(processed_image)

        print("HOG feature shape:", features.shape)

        # Step 3: Predict
        prediction = model.predict(features)[0]

        print("Predicted character:", prediction)

        # Step 4: Display result
        result_label.config(
            text=str(prediction),
            fg=ACCENT
        )

        # Step 5: Top-3 predictions
        top3 = get_top3(features)

        if top3:

            info_text = "Top 3:  " + "   |   ".join(
                f"{c} ({p:.0f}%)" for c, p in top3
            )

        else:

            info_text = "Character recognized successfully"

        prediction_info.config(
            text=info_text,
            fg="#22C55E"
        )

        status_label.config(
            text="Prediction completed successfully!",
            fg="#22C55E"
        )

        root.update_idletasks()

        print("Prediction displayed successfully.")

    except Exception as error:

        print("Prediction Error:", error)

        status_label.config(
            text="Prediction failed!",
            fg="#F87171"
        )

        messagebox.showerror(
            "Prediction Error",
            str(error),
            parent=root
        )


# ==================================================
# HEADER
# ==================================================

header = tk.Frame(root, bg=WINDOW_BG)
header.pack(fill="x", pady=(14, 8))

tk.Label(
    header,
    text="✦  CHARACTER STUDIO",
    font=("Arial", 24, "bold"),
    fg=TEXT_COLOR,
    bg=WINDOW_BG
).pack()

tk.Label(
    header,
    text="HANDWRITTEN CHARACTER RECOGNITION",
    font=("Arial", 9, "bold"),
    fg=ACCENT,
    bg=WINDOW_BG
).pack(pady=(3, 0))


# ==================================================
# FOOTER
# ==================================================

footer = tk.Frame(root, bg=WINDOW_BG)
footer.pack(side="bottom", pady=(2, 8))

tk.Label(
    footer,
    text="Designed & Developed by Ineth Didulanga",
    font=("Arial", 10, "bold"),
    fg=ACCENT,
    bg=WINDOW_BG
).pack()

tk.Label(
    footer,
    text="Machine Learning Project  |  2026",
    font=("Arial", 8),
    fg=MUTED_TEXT,
    bg=WINDOW_BG
).pack(pady=2)


# ==================================================
# CANVAS SECTION
# ==================================================

canvas_card = tk.Frame(
    root,
    bg=CARD_BG,
    padx=12,
    pady=10
)

canvas_card.pack(pady=6)

canvas_header = tk.Frame(canvas_card, bg=CARD_BG)
canvas_header.pack(fill="x", pady=(0, 8))

tk.Label(
    canvas_header,
    text="Drawing Workspace",
    font=("Arial", 12, "bold"),
    fg=TEXT_COLOR,
    bg=CARD_BG
).pack(side="left")

tk.Label(
    canvas_header,
    text="Draw a character using your mouse",
    font=("Arial", 9),
    fg=MUTED_TEXT,
    bg=CARD_BG
).pack(side="right")

canvas = tk.Canvas(
    canvas_card,
    width=CANVAS_WIDTH,
    height=CANVAS_HEIGHT,
    bg="white",
    cursor="cross",
    highlightthickness=2,
    highlightbackground="#334155"
)

canvas.pack()


# ==================================================
# DRAWING FUNCTIONS
# ==================================================

def draw_dot(x, y):

    radius = brush_size / 2

    canvas.create_oval(
        x - radius,
        y - radius,
        x + radius,
        y + radius,
        fill=current_color,
        outline=current_color
    )

    image_draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=current_color
    )


def start_draw(event):

    global last_x, last_y

    last_x = event.x
    last_y = event.y

    draw_dot(event.x, event.y)

    reset_prediction()


def draw(event):

    global last_x, last_y

    if last_x is None or last_y is None:
        return

    x = event.x
    y = event.y

    canvas.create_line(
        last_x,
        last_y,
        x,
        y,
        fill=current_color,
        width=brush_size,
        capstyle=tk.ROUND,
        joinstyle=tk.ROUND,
        smooth=True,
        splinesteps=36
    )

    image_draw.line(
        [(last_x, last_y), (x, y)],
        fill=current_color,
        width=brush_size
    )

    radius = brush_size / 2

    image_draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=current_color
    )

    last_x = x
    last_y = y


def stop_draw(event):

    global last_x, last_y

    last_x = None
    last_y = None


canvas.bind("<Button-1>", start_draw)
canvas.bind("<B1-Motion>", draw)
canvas.bind("<ButtonRelease-1>", stop_draw)


# ==================================================
# TOOLBAR
# ==================================================

tools_card = tk.Frame(
    root,
    bg=CARD_BG,
    padx=18,
    pady=10
)

tools_card.pack(
    pady=6,
    fill="x",
    padx=65
)


# ==================================================
# COLOR PALETTE
# ==================================================

color_section = tk.Frame(tools_card, bg=CARD_BG)
color_section.pack(side="left", padx=(0, 25))

tk.Label(
    color_section,
    text="BRUSH COLOR",
    font=("Arial", 9, "bold"),
    fg=MUTED_TEXT,
    bg=CARD_BG
).pack(anchor="w", pady=(0, 7))


palette = [
    "#000000",
    "#EF4444",
    "#3B82F6",
    "#22C55E",
    "#A855F7",
    "#F97316",
    "#EAB308",
    "#FFFFFF"
]

color_buttons = []


def select_color(color):

    global current_color

    current_color = color

    color_status.config(
        text="Brush: " + color.upper()
    )

    mode_status.config(
        text="DRAW MODE",
        fg="#22C55E"
    )

    for btn, btn_color in color_buttons:

        btn.config(highlightthickness=0)

        if btn_color == color:

            btn.config(
                highlightthickness=2,
                highlightbackground=ACCENT
            )

    eraser_button.config(bg=SECONDARY_BG)

    update_preview()


for color in palette:

    btn = tk.Button(
        color_section,
        bg=color,
        width=3,
        height=1,
        relief="flat",
        cursor="hand2",
        command=lambda c=color: select_color(c)
    )

    btn.pack(side="left", padx=3)

    color_buttons.append((btn, color))


color_buttons[0][0].config(
    highlightthickness=2,
    highlightbackground=ACCENT
)


# ==================================================
# CUSTOM COLOR
# ==================================================

def choose_custom_color():

    result = colorchooser.askcolor(
        title="Choose Brush Color",
        parent=root
    )

    if result[1]:
        select_color(result[1])


custom_color_button = tk.Button(
    color_section,
    text="+",
    font=("Arial", 14, "bold"),
    bg=SECONDARY_BG,
    fg=TEXT_COLOR,
    width=3,
    relief="flat",
    cursor="hand2",
    command=choose_custom_color
)

custom_color_button.pack(side="left", padx=4)


# ==================================================
# BRUSH SIZE
# ==================================================

brush_section = tk.Frame(tools_card, bg=CARD_BG)
brush_section.pack(side="left", padx=15)

tk.Label(
    brush_section,
    text="BRUSH SIZE",
    font=("Arial", 9, "bold"),
    fg=MUTED_TEXT,
    bg=CARD_BG
).pack(anchor="w")


def change_brush(value):

    global brush_size

    brush_size = int(float(value))

    update_preview()


brush_slider = tk.Scale(
    brush_section,
    from_=2,
    to=25,
    orient="horizontal",
    length=130,
    command=change_brush,
    bg=CARD_BG,
    fg=TEXT_COLOR,
    troughcolor=SECONDARY_BG,
    activebackground=ACCENT,
    highlightthickness=0,
    bd=0
)

brush_slider.set(DEFAULT_BRUSH)
brush_slider.pack()


# ==================================================
# BRUSH PREVIEW
# ==================================================

preview_section = tk.Frame(tools_card, bg=CARD_BG)
preview_section.pack(side="left", padx=15)

tk.Label(
    preview_section,
    text="PREVIEW",
    font=("Arial", 9, "bold"),
    fg=MUTED_TEXT,
    bg=CARD_BG
).pack(anchor="w")

preview_canvas = tk.Canvas(
    preview_section,
    width=55,
    height=42,
    bg=CARD_BG,
    highlightthickness=0
)

preview_canvas.pack()


def update_preview():

    preview_canvas.delete("all")

    preview_canvas.create_oval(
        27 - brush_size / 2,
        21 - brush_size / 2,
        27 + brush_size / 2,
        21 + brush_size / 2,
        fill=current_color,
        outline=current_color
    )


update_preview()


# ==================================================
# ERASER
# ==================================================

def use_eraser():

    global current_color

    current_color = "white"

    color_status.config(text="Eraser selected")

    mode_status.config(
        text="ERASER MODE",
        fg="#F87171"
    )

    eraser_button.config(bg="#B91C1C")

    for btn, color in color_buttons:
        btn.config(highlightthickness=0)

    update_preview()


eraser_button = tk.Button(
    tools_card,
    text="⌫  Eraser",
    font=("Arial", 10, "bold"),
    bg=SECONDARY_BG,
    fg=TEXT_COLOR,
    width=10,
    height=2,
    relief="flat",
    cursor="hand2",
    command=use_eraser
)

eraser_button.pack(side="right", padx=(10, 0))


# ==================================================
# CANVAS ACTIONS
# ==================================================

def clear_canvas():

    global image, image_draw

    canvas.delete("all")

    image = Image.new(
        "RGB",
        (CANVAS_WIDTH, CANVAS_HEIGHT),
        "white"
    )

    image_draw = ImageDraw.Draw(image)

    reset_prediction()

    status_label.config(
        text="Canvas cleared",
        fg="#FBBF24"
    )


def reset_canvas():

    global current_color, brush_size

    clear_canvas()

    current_color = "#000000"
    brush_size = DEFAULT_BRUSH

    brush_slider.set(DEFAULT_BRUSH)

    select_color("#000000")

    status_label.config(
        text="Application reset successfully",
        fg="#22C55E"
    )


# ==================================================
# SAVE DRAWING
# ==================================================

def save_image():

    file_path = filedialog.asksaveasfilename(
        parent=root,
        defaultextension=".png",
        filetypes=[
            ("PNG Image", "*.png"),
            ("JPEG Image", "*.jpg")
        ],
        title="Save Your Drawing"
    )

    if not file_path:
        return

    try:

        image.save(file_path)

        status_label.config(
            text="Drawing saved successfully",
            fg="#22C55E"
        )

        messagebox.showinfo(
            "Save Successful",
            "Your drawing has been saved!",
            parent=root
        )

    except Exception as error:

        messagebox.showerror(
            "Save Error",
            str(error),
            parent=root
        )


# ==================================================
# ACTION BUTTONS
# ==================================================

actions = tk.Frame(root, bg=WINDOW_BG)
actions.pack(pady=8)


def create_button(parent, text, command, color):

    return tk.Button(
        parent,
        text=text,
        command=command,
        font=("Arial", 10, "bold"),
        bg=color,
        fg="white",
        activebackground=color,
        activeforeground="white",
        width=15,
        height=2,
        relief="flat",
        cursor="hand2",
        bd=0
    )


create_button(
    actions,
    "CLEAR CANVAS",
    clear_canvas,
    "#B45353"
).grid(row=0, column=0, padx=8)

create_button(
    actions,
    "RESET ALL",
    reset_canvas,
    "#475569"
).grid(row=0, column=1, padx=8)

create_button(
    actions,
    "SAVE DRAWING",
    save_image,
    "#2563EB"
).grid(row=0, column=2, padx=8)


# PREDICT BUTTON

predict_button = create_button(
    actions,
    "✦  PREDICT",
    predict_character,
    "#0284C7"
)

predict_button.config(
    font=("Arial", 11, "bold"),
    width=18
)

predict_button.grid(row=0, column=3, padx=8)


# ==================================================
# PREDICTION RESULT
# ==================================================

result_card = tk.Frame(
    root,
    bg=CARD_BG,
    padx=25,
    pady=6
)

result_card.pack(pady=4)

tk.Label(
    result_card,
    text="PREDICTED CHARACTER",
    font=("Arial", 9, "bold"),
    fg=MUTED_TEXT,
    bg=CARD_BG
).pack()

result_label = tk.Label(
    result_card,
    text="?",
    font=("Arial", 30, "bold"),
    fg=MUTED_TEXT,
    bg=CARD_BG,
    width=4
)

result_label.pack()

prediction_info = tk.Label(
    result_card,
    text="Draw a character and click Predict",
    font=("Arial", 9),
    fg=MUTED_TEXT,
    bg=CARD_BG
)

prediction_info.pack(pady=(0, 3))


# ==================================================
# STATUS BAR
# ==================================================

status_frame = tk.Frame(root, bg=WINDOW_BG)

status_frame.pack(
    fill="x",
    padx=75,
    pady=(2, 0)
)

color_status = tk.Label(
    status_frame,
    text="Brush: #000000",
    font=("Arial", 9),
    fg=MUTED_TEXT,
    bg=WINDOW_BG
)

color_status.pack(side="left")

mode_status = tk.Label(
    status_frame,
    text="DRAW MODE",
    font=("Arial", 9, "bold"),
    fg="#22C55E",
    bg=WINDOW_BG
)

mode_status.pack(side="right")


status_label = tk.Label(
    root,
    text="Ready to create something!",
    font=("Arial", 9),
    fg="#22C55E",
    bg=WINDOW_BG
)

status_label.pack(pady=4)


# ==================================================
# KEYBOARD SHORTCUTS
# ==================================================

root.bind("<Return>", predict_character)


# ==================================================
# RUN APPLICATION
# ==================================================

print("Starting Character Studio...")

root.mainloop()
