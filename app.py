
import streamlit as st
import joblib
import requests
import pytesseract

from PIL import Image
from pathlib import Path
from urllib.parse import urlparse


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "fake_news_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #fff8e7, #ffffff);
}

.main-title {
    text-align: center;
    color: #925b13;
    font-size: 40px;
    font-weight: 800;
    padding-top: 15px;
}

.sub-title {
    text-align: center;
    color: #777777;
    font-size: 16px;
    margin-bottom: 30px;
}

div.stButton > button {
    background: linear-gradient(90deg, #b8860b, #e0ad35);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: #8b5a12;
    color: white;
}

div[data-testid="stTextArea"] textarea,
div[data-testid="stTextInput"] input {
    border: 1px solid #d6b66b;
    border-radius: 10px;
}

div[data-testid="stFileUploader"] {
    background: #fffdf7;
    border: 1px dashed #d6b66b;
    border-radius: 12px;
    padding: 15px;
}

.footer {
    text-align: center;
    color: #925b13;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD MACHINE LEARNING MODEL
# ==================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Fake news model not found.")

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError("TF-IDF vectorizer not found.")

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


try:
    model, vectorizer = load_model()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ==================================================
# 4. NEWS PREDICTION FUNCTION
# ==================================================

def normalize_label(label):

    value = str(label).strip().upper()

    if value in ["FAKE", "FALSE", "0", "0.0"]:
        return "FAKE"

    if value in ["REAL", "TRUE", "1", "1.0"]:
        return "REAL"

    return value


def predict_news(news_text):

    if not news_text or not news_text.strip():
        return None, None

    # Convert text into numerical TF-IDF features
    features = vectorizer.transform([news_text])

    # Predict using Logistic Regression
    raw_prediction = model.predict(features)[0]

    prediction = normalize_label(raw_prediction)

    confidence = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(features)[0]

        confidence = float(max(probabilities) * 100)

    return prediction, confidence


# ==================================================
# 5. DISPLAY PREDICTION RESULT
# ==================================================

def show_result(news_text, source):

    prediction, confidence = predict_news(news_text)

    if prediction is None:
        st.warning("No text available for prediction.")
        return

    st.markdown("---")
    st.subheader(f"{source} Result")

    if prediction == "FAKE":

        st.error("🚨 FAKE NEWS DETECTED")

    elif prediction == "REAL":

        st.success("✅ REAL NEWS PREDICTED")

    else:

        st.warning(f"Prediction: {prediction}")

    if confidence is not None:

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

    st.info(
        "This is a prediction from your trained Machine Learning "
        "model, not independent fact verification."
    )


# ==================================================
# 6. JINA AI READER API
# ==================================================

def extract_article_text(url):

    parsed = urlparse(url)

    if parsed.scheme not in ["http", "https"]:
        raise ValueError("Enter a valid HTTP or HTTPS news URL.")

    if not parsed.hostname:
        raise ValueError("Invalid website URL.")

    # Read API key from Streamlit secrets
    api_key = st.secrets.get("JINA_API_KEY", "")

    # Jina Reader endpoint
    reader_url = "https://r.jina.ai/" + url

    headers = {
        "Accept": "text/plain"
    }

    if api_key:

        headers["Authorization"] = f"Bearer {api_key}"

    response = requests.get(
        reader_url,
        headers=headers,
        timeout=60
    )

    response.raise_for_status()

    extracted_text = response.text.strip()

    if len(extracted_text) < 100:

        raise ValueError(
            "Not enough article text was extracted."
        )

    return extracted_text


# ==================================================
# 7. WEBSITE HEADER
# ==================================================

st.markdown(
    '<div class="main-title">📰 Fake News Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Detect suspicious news using Machine Learning, NLP and OCR'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ==================================================
# 8. THREE DETECTION TABS
# ==================================================

tab1, tab2, tab3 = st.tabs([
    "📝 Text Detection",
    "🔗 URL Detection",
    "🖼️ Image Detection"
])


# ==================================================
# 9. TEXT DETECTION
# ==================================================

with tab1:

    st.subheader("Check News Using Text")

    st.write(
        "Paste your news article to check whether "
        "the model predicts it as fake or real."
    )

    news_text = st.text_area(
        "Enter News Text:",
        height=220,
        placeholder="Paste your news article here..."
    )

    if st.button("🔍 Check Text News", key="text_button"):

        if news_text.strip():

            show_result(
                news_text,
                "Text Detection"
            )

        else:

            st.warning("Please enter some news text.")


# ==================================================
# 10. AUTOMATIC URL DETECTION
# ==================================================

with tab2:

    st.subheader("Check News Using Website URL")

    st.write(
        "Paste a news article URL. The application will "
        "automatically extract and analyze the article."
    )

    news_url = st.text_input(
        "Paste News Article URL:",
        placeholder="https://example.com/news-article",
        key="url_input"
    )

    if st.button("🔍 Analyze News URL", key="url_button"):

        if not news_url.strip():

            st.warning("Please enter a news URL.")

        else:

            try:

                with st.spinner(
                    "Reading article using Jina AI..."
                ):

                    extracted_text = extract_article_text(
                        news_url.strip()
                    )

                st.success("Article extracted successfully!")

                show_result(
                    extracted_text,
                    "URL Detection"
                )

                with st.expander("View Extracted Article Text"):

                    st.write(extracted_text)

            except requests.exceptions.Timeout:

                st.error(
                    "Article extraction timed out. "
                    "Please try again."
                )

            except requests.exceptions.HTTPError as e:

                st.error(
                    f"Article extraction service returned an error: {e}"
                )

            except requests.exceptions.RequestException as e:

                st.error(f"Connection error: {e}")

            except Exception as e:

                st.error(f"Unable to analyze this URL: {e}")


# ==================================================
# 11. IMAGE DETECTION USING OCR
# ==================================================

with tab3:

    st.subheader("Check News Using an Image")

    st.write(
        "Upload a news screenshot or image. "
        "OCR extracts the text for prediction."
    )

    uploaded_image = st.file_uploader(
        "Upload News Image:",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_image is not None:

        try:

            image = Image.open(uploaded_image).convert("RGB")

            st.image(
                image,
                caption="Uploaded News Image",
                use_container_width=True
            )

            if st.button(
                "🔍 Analyze Image News",
                key="image_button"
            ):

                with st.spinner("Extracting text using OCR..."):

                    extracted_text = pytesseract.image_to_string(
                        image
                    )

                if extracted_text.strip():

                    st.success("Image text extracted successfully!")

                    show_result(
                        extracted_text,
                        "Image Detection"
                    )

                    with st.expander("View Extracted Image Text"):

                        st.write(extracted_text)

                else:

                    st.warning(
                        "No readable text found in this image."
                    )

        except Exception as e:

            st.error(f"Image processing error: {e}")


# ==================================================
# 12. FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <b>Fake News Detection System</b><br>
    NLP | TF-IDF | Logistic Regression | OCR | Jina AI Reader<br>
    College Mini Project
</div>
""", unsafe_allow_html=True)
