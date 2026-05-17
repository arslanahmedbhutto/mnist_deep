# MNIST Digit Recognizer

A Streamlit web app for handwritten digit recognition using a trained MNIST model.

## What this app does

- Loads a Keras/TensorFlow MNIST model from `mnist_model.keras` or `mnist_model.h5`
- Lets users draw a digit or upload a digit image
- Preprocesses the input to 28×28 grayscale and predicts the digit
- Displays confidence and a probability chart for all digits

## Files included

- `app.py` — Streamlit application entrypoint
- `requirements.txt` — Python dependencies
- `mnist_model.keras` — trained Keras model file
- `mnist_model.h5` — alternate trained model file
- `mnist_deep_learning_first_program.ipynb` — notebook for reference

## Setup

1. Create and activate a Python environment:

   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the app:

   ```bash
   streamlit run app.py
   ```

## Usage

- Open the app in your browser when Streamlit starts.
- Draw a digit in the canvas or upload a digit image.
- Click `Predict` to get the predicted digit and confidence.

## Notes

- The app tries to load `mnist_model.keras` first, then `mnist_model.h5`, and falls back to the same directory.
- If the model file is missing, Streamlit shows an error message.
