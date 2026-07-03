from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = load_model("model/mobilenetv2_batik_lasem.keras")

classes = [
    "Gunung Ringgit",
    "Kricak_Watu Pecah",
    "Latohan",
    "Nyuk Pitu",
    "Seritan"
]

motif_info = {
    "Gunung Ringgit": {
        "filosofi": "Melambangkan kemakmuran, kestabilan hidup, dan harapan akan kesejahteraan masyarakat.",
        "sejarah": "Motif Gunung Ringgit merupakan motif khas Batik Lasem yang terinspirasi dari bentuk gunung sebagai simbol kekuatan dan kehidupan."
    },

    "Kricak_Watu Pecah": {
        "filosofi": "Menggambarkan keteguhan hati, kerja keras, dan kemampuan menghadapi berbagai tantangan hidup.",
        "sejarah": "Motif ini terinspirasi dari batu-batu pecah yang banyak dijumpai di wilayah Lasem."
    },

    "Latohan": {
        "filosofi": "Melambangkan kesederhanaan, kebersamaan, dan hubungan masyarakat pesisir dengan alam.",
        "sejarah": "Terinspirasi dari tanaman laut Latoh yang banyak dikonsumsi masyarakat pesisir Lasem."
    },

    "Nyuk Pitu": {
        "filosofi": "Melambangkan keberuntungan, perlindungan, dan harapan akan kehidupan yang lebih baik.",
        "sejarah": "Motif Nyuk Pitu merupakan motif klasik Batik Lasem yang memiliki pengaruh budaya Tionghoa."
    },

    "Seritan": {
        "filosofi": "Menggambarkan ketelitian, keharmonisan, dan keindahan dalam kehidupan.",
        "sejarah": "Motif Seritan berkembang sebagai salah satu motif tradisional yang diwariskan turun-temurun di Lasem."
    }
}


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    img_path = None
    confidence = None
    filosofi = None
    sejarah = None

    if request.method == "POST":

        file = request.files["image"]

        if file:

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                file.filename
            )

            file.save(filepath)

            img = image.load_img(
                filepath,
                target_size=(224, 224)
            )

            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            pred = model.predict(img_array)

            class_index = np.argmax(pred)
            confidence = float(np.max(pred)) * 100

            if confidence < 90:

                prediction = "Tidak Dikenali"

                filosofi = (
                    "Motif tidak termasuk dalam dataset Batik Lasem."
                )

                sejarah = (
                    "Sistem tidak dapat menemukan informasi sejarah untuk gambar yang diunggah."
                )

            else:

                prediction = classes[class_index]

                filosofi = motif_info[prediction]["filosofi"]

                sejarah = motif_info[prediction]["sejarah"]

            img_path = filepath

    return render_template(
        "index.html",
        prediction=prediction,
        img_path=img_path,
        confidence=confidence,
        filosofi=filosofi,
        sejarah=sejarah
    )


if __name__ == "__main__":
    app.run(debug=True)