import os
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request, jsonify
from PIL import Image

app = Flask(__name__)

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

IMG_SIZE = (224, 224)
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

MODEL_PATH = "brain_tumor_model.keras"

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "brain_tumor_model.keras not found. "
        "Put your trained model in the same folder as app.py."
    )

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "No image uploaded."
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "Please select an MRI image."
        }), 400

    try:

        # Open image
        image = Image.open(file).convert("RGB")

        # Resize
        image = image.resize(IMG_SIZE)

        # Convert to numpy
        image_array = np.array(
            image,
            dtype=np.float32
        )

        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # --------------------------------------------------
        # IMPORTANT:
        # SAME PREPROCESSING USED BY MOBILENETV2
        # --------------------------------------------------

        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )

        # Prediction
        prediction = model.predict(
            image_array,
            verbose=0
        )[0][0]

        prediction = float(prediction)

        # --------------------------------------------------
        # CLASSIFICATION
        # --------------------------------------------------

        if prediction >= 0.5:

            result = "Tumor Detected"

        else:

            result = "No Tumor Detected"

        tumor_probability = prediction * 100

        no_tumor_probability = (
            1 - prediction
        ) * 100

        return jsonify({

            "result": result,

            "score": round(
                prediction,
                4
            ),

            "tumor_probability": round(
                tumor_probability,
                2
            ),

            "no_tumor_probability": round(
                no_tumor_probability,
                2
            )

        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 400


# --------------------------------------------------
# RUN SERVER
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )