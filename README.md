# Smart Waste Classification — Streamlit

A Streamlit web app for the trained MobileNetV2 waste classification model.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Upload these files to a GitHub repository.
2. Open https://share.streamlit.io/
3. Choose **Create app** and select the repository and branch.
4. Set the main file path to `app.py`.
5. Deploy.

The model file is already unpacked into the `.keras` archive format expected by Keras.
Image preprocessing mirrors the supplied notebook (224×224, RGB, centered black padding, values scaled to [0, 1]).
