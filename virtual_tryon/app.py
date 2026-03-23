import os
import time
import base64
import requests
import shutil
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from gradio_client import Client, handle_file

# Load environment variables
load_dotenv()

app = Flask(__name__)
CORS(app)

# Create folders for temporary storage
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 🔹 Convert filepath → base64
def get_file_base64(filepath):
    try:
        with open(filepath, "rb") as image_file:
            base64_content = base64.b64encode(image_file.read()).decode("utf-8")
            return f"data:image/jpeg;base64,{base64_content}"
    except Exception as e:
        print("Base64 error:", e)
        return None

# 🔹 Home route
@app.route("/")
def index():
    return render_template("index.html")

# 🔹 Generate route
@app.route("/generate", methods=["POST"])
def generate():
    try:
        # Get files
        person_file = request.files.get("person_image")
        cloth_file = request.files.get("cloth_image")

        if not person_file or not cloth_file:
            return jsonify({"error": "Please upload both images"}), 400

        # Optional input
        description = request.form.get("garment_des", "A person wearing the provided clothing")

        # Save files temporarily for gradio_client
        person_path = os.path.join(UPLOAD_FOLDER, f"person_{int(time.time())}.jpg")
        cloth_path = os.path.join(UPLOAD_FOLDER, f"cloth_{int(time.time())}.jpg")
        
        person_file.save(person_path)
        cloth_file.save(cloth_path)

        try:
            print(f"Connecting to Hugging Face (IDM-VTON)...")
            # Using HF_TOKEN from environment if available to bypass unlogged user quotas
            hf_token = os.getenv("HF_TOKEN")
            client = Client("yisol/IDM-VTON", token=hf_token)
            
            # Predict
            result = client.predict(
                dict={
                    "background": handle_file(person_path), 
                    "layers": [], 
                    "composite": handle_file(person_path)
                },
                garm_img=handle_file(cloth_path),
                garment_des=description,
                is_checked=True,
                is_checked_crop=False,
                denoise_steps=30,
                seed=42,
                api_name="/tryon"
            )

            # result is a tuple (output_path, masked_img_path)
            output_filepath = result[0]
            
            # Convert the result image to base64
            image_b64 = get_file_base64(output_filepath)

            if not image_b64:
                return jsonify({"error": "Failed to process result image"}), 500

            # Clean up temporary uploads
            if os.path.exists(person_path): os.remove(person_path)
            if os.path.exists(cloth_path): os.remove(cloth_path)

            return jsonify({"image_url": image_b64})

        except Exception as api_err:
            print("Hugging Face API ERROR:", str(api_err))
            return jsonify({"error": f"Hugging Face Service Error: {str(api_err)}"}), 500

    except Exception as e:
        print("ERROR:", str(e))
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)