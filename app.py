from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os
import base64
from io import BytesIO

app = Flask(__name__)
model = tf.keras.models.load_model('model/plant_disease_model.h5')

with open('pesticide_data.json') as f:
    pesticide_map = json.load(f)

classes = list(pesticide_map.keys())

def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB').resize((128, 128))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

def preprocess_image_from_bytes(img_bytes):
    img = Image.open(BytesIO(img_bytes)).convert('RGB').resize((128, 128))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    pesticide = None
    image_path = None

    if request.method == 'POST':
        image_data = request.form.get('image_data')
        os.makedirs('static', exist_ok=True)

        if image_data:
            header, encoded = image_data.split(",", 1)
            img_bytes = base64.b64decode(encoded)
            image_path = os.path.join('static', 'captured.jpg')
            with open(image_path, 'wb') as f:
                f.write(img_bytes)
            img = preprocess_image_from_bytes(img_bytes)
        else:
            file = request.files['image']
            image_path = os.path.join('static', file.filename)
            file.save(image_path)
            img = preprocess_image(image_path)

        pred = model.predict(img)
        confidence = round(np.max(pred) * 100, 2)
        disease = classes[np.argmax(pred)]

        prediction = f"Disease Detected: {disease} ({confidence}%)"
        pesticide = f"Recommended Pesticide: {pesticide_map[disease]}"

    return render_template('index.html', prediction=prediction, pesticide=pesticide, image_path=image_path)

if __name__ == '__main__':
    app.run(debug=True)
