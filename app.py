from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)

model = load_model("plant_model.h5")

classes = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy"
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    if 'file' not in request.files:
        return render_template(
            'index.html',
            prediction="No file uploaded"
        )

    file = request.files['file']

    if file.filename == '':
        return render_template(
            'index.html',
            prediction="Please select an image"
        )

    filepath = "temp.jpg"
    file.save(filepath)

    img = image.load_img(
        filepath,
        target_size=(128,128)
    )

    img = image.img_to_array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    result = model.predict(img, verbose=0)

    pred_index = np.argmax(result)

    prediction = classes[pred_index]

    confidence = round(
        np.max(result) * 100,
        2
    )

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence
    )

if __name__ == "__main__":
    app.run(debug=True)