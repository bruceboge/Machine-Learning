# Coffee Leaf Disease Detection

A Streamlit app that classifies a coffee-leaf photo as **Diseased** or **Health**. It does not identify a specific disease.

## Run locally

Install the app dependencies and launch it from the project directory:

```powershell
python -m pip install streamlit numpy pillow ai-edge-litert
streamlit run app.py
```

The app loads the TFLite model and class-label metadata from `Coffe_Leaf_Disease_Models/`. A TensorFlow installation can also enable the native Keras model backend.

Upload a JPG, JPEG, or PNG photo, or capture one with your camera. The app resizes the image to 224 by 224 pixels and applies the MobileNetV2 `[-1, 1]` input normalization.

## Deploy on Streamlit Community Cloud

Deploy `app.py` from the repository root. Make sure `requirements.txt` and the complete `Coffe_Leaf_Disease_Models/` folder are committed to the selected GitHub branch; the app needs the TFLite model and its matching class-label JSON.
