import os
import sys
import subprocess
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, send_file

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
TEMPLATES_DIR = os.path.join(PROJECT_ROOT, "templates")
STATIC_DIR = os.path.join(PROJECT_ROOT, "static")

POSE_SCRIPT = os.path.join(PROJECT_ROOT, "src", "api", "pose.py")
PREPROCESS_SCRIPT = os.path.join(PROJECT_ROOT, "src", "api", "preprocessing.py")
OVERLAY_SCRIPT = os.path.join(PROJECT_ROOT, "src", "api", "overlay.py")

USER_IMAGE = os.path.join(DATA_DIR, "user.jpg")
GARMENT_IMAGE = os.path.join(DATA_DIR, "shirt.png")
CLEAN_GARMENT_IMAGE = os.path.join(RESULTS_DIR, "cloth_clean.png")
FINAL_IMAGE = os.path.join(RESULTS_DIR, "final_overlay.jpg")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

app = Flask(
    __name__,
    template_folder=TEMPLATES_DIR,
    static_folder=STATIC_DIR
)


def save_uploaded_image(file_storage, output_path):
    file_bytes = np.frombuffer(file_storage.read(), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image upload.")
    cv2.imwrite(output_path, image)



@app.route("/")
def home():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    try:
        user_file = request.files.get("user_image")
        cloth_file = request.files.get("cloth_image")

        if not user_file or not cloth_file:
            return " Please upload both images."

        save_uploaded_image(user_file, USER_IMAGE)
        save_uploaded_image(cloth_file, GARMENT_IMAGE)

        subprocess.run([sys.executable, PREPROCESS_SCRIPT], check=True, cwd=PROJECT_ROOT)
        subprocess.run([sys.executable, POSE_SCRIPT], check=True, cwd=PROJECT_ROOT)
        subprocess.run([sys.executable, OVERLAY_SCRIPT], check=True, cwd=PROJECT_ROOT)

       
        if not os.path.exists(FINAL_IMAGE):
            return " Final image not created. Check overlay.py"

        return redirect(url_for("result"))

    except subprocess.CalledProcessError as e:
        return f" Error running AI modules:<br>{e}"
    except ValueError as e:
        return f" {e}"

@app.route("/result")
def result():
    import time
    if not os.path.exists(FINAL_IMAGE):
        return " No result image found."

    return render_template("result.html", ts=int(time.time()))

@app.route("/final")
def final_image():   
    if os.path.exists(FINAL_IMAGE):
        return send_file(FINAL_IMAGE, mimetype="image/jpeg")
    return " Image not found."


@app.route("/preview/user")
def preview_user_image():
    if os.path.exists(USER_IMAGE):
        return send_file(USER_IMAGE)
    return " Image not found.", 404


@app.route("/preview/garment")
def preview_garment_image():
    if os.path.exists(CLEAN_GARMENT_IMAGE):
        return send_file(CLEAN_GARMENT_IMAGE)
    if os.path.exists(GARMENT_IMAGE):
        return send_file(GARMENT_IMAGE)
    return " Image not found.", 404


@app.route("/download")
def download_result():
    if os.path.exists(FINAL_IMAGE):
        return send_file(FINAL_IMAGE, as_attachment=True, download_name="v-fit-result.jpg")
    return " Image not found.", 404



if __name__ == "__main__":
    app.run(debug=True)
