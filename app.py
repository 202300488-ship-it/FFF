try:
    import streamlit as st
    from ultralytics import YOLO
    from PIL import Image
    import numpy as np
    import cv2
    import pandas as pd
    from datetime import datetime
except ImportError as e:
    # Provide a helpful runtime error with instructions to install dependencies
    raise ImportError(
        "Missing required packages to run this app.\n"
        "Please create a virtual environment and install dependencies:\n"
        "  py -3.11 -m venv .venv    # or use your Python 3.11 path\n"
        "  .\.venv\Scripts\Activate.ps1\n"
        "  python -m pip install --upgrade pip wheel setuptools\n"
        "  python -m pip install -r requirements.txt\n"
        "Or run the included setup_env.ps1 script from PowerShell."
    ) from e

# Page setup
st.set_page_config(page_title="🦷 Dental AI Detector", layout="wide")

# Load model (cached for speed)
@st.cache_resource
def load_model():
    return YOLO('dental_ai_model.pt')  # ensure this file is in the same folder

model = load_model()

# Title
st.title("🦷 Dental AI Detector")
st.write("Upload a dental X-ray or oral photo to detect caries and lesions.")

# Sidebar settings
conf = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)

# File uploader
file = st.file_uploader("Choose an image", type=["jpg","jpeg","png","bmp","tiff"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)
    
    # Predict
    with st.spinner("Analyzing..."):
        results = model.predict(source=np.array(img), conf=conf)
    
    # Display annotated image
    annotated = results[0].plot()
    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    st.image(annotated, caption="Detection Results", use_column_width=True)
    
    # Detailed findings
    data = []
    for i, box in enumerate(results[0].boxes):
        cls = int(box.cls[0]); name = model.names[cls]
        score = float(box.conf[0]) * 100
        data.append({"Finding #": i+1, "Condition": name, "Confidence (%)": f"{score:.1f}"})
    df = pd.DataFrame(data)
    st.table(df)
    
    # Export report
    report = f"Dental AI Report - {datetime.now():%Y-%m-%d %H:%M:%S}\n"
    for row in data:
        report += f"{row['Finding #']}. {row['Condition']} - {row['Confidence (%)']}%\n"
    st.download_button("Download Report", data=report, file_name="dental_report.txt")
