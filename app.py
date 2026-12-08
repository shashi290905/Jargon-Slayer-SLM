
import streamlit as st
import json
import os
from datetime import datetime

from inference import load_model, predict_message


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Jargon Slayer SLM",
    page_icon="🧵",
    layout="centered"
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "Evaluation_Results"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #ffffff;
}

h1, h2, h3 {
    color: #142D4E;
}

.stButton > button {
    background-color: #F28C28;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 24px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #D97616;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# MODEL LOADING AND CACHING
# ==================================================

@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


# ==================================================
# HEADER
# ==================================================

st.title("🧵 Jargon Slayer SLM")

st.subheader(
    "Hinglish Textile Business Message Understanding"
)

st.write("""
Convert unstructured Hinglish textile customer messages
into structured information using a fine-tuned
Qwen2.5-1.5B-Instruct model with LoRA.
""")

st.divider()


# ==================================================
# SAMPLE MESSAGES
# ==================================================

examples = [
    "Mujhe 50 meter red cotton chahiye",
    "Poly cotton ka latest market bhav kya hai?",
    "Black silk available hai kya?",
    "Sir 100 kg white polyester order karna hai",
    "Mera order kab tak deliver hoga?"
]

selected = st.selectbox(
    "Try an example message",
    ["Choose an example"] + examples
)


# ==================================================
# CUSTOMER MESSAGE INPUT
# ==================================================

default_message = (
    "" if selected == "Choose an example"
    else selected
)

message = st.text_area(
    "Customer Message",
    value=default_message,
    height=120,
    placeholder="Example: Mujhe 50 meter blue cotton chahiye"
)


# ==================================================
# SESSION STATE
# ==================================================

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "last_message" not in st.session_state:
    st.session_state.last_message = None


# ==================================================
# EXTRACT INFORMATION
# ==================================================

if st.button(
    "Extract Information",
    use_container_width=True
):

    if not message.strip():

        st.warning("Please enter a customer message.")

    else:

        try:

            with st.spinner(
                "Loading model and extracting information..."
            ):

                model, tokenizer, system_prompt = get_model()

                prediction, raw_output, success = predict_message(
                    message,
                    model,
                    tokenizer,
                    system_prompt
                )

            if success:

                st.session_state.prediction = prediction
                st.session_state.last_message = message

                st.success(
                    "Information extracted successfully!"
                )

            else:

                st.session_state.prediction = None

                st.error("Unable to parse model output.")
                st.code(raw_output)

        except Exception as error:

            st.error(f"Error: {str(error)}")


# ==================================================
# DISPLAY EXTRACTED INFORMATION
# ==================================================

prediction = st.session_state.prediction

if prediction is not None:

    st.divider()

    st.markdown("## Extracted Information")

    fields = [
        "item",
        "quantity",
        "unit",
        "color",
        "intent"
    ]

    columns = st.columns(2)

    for index, field in enumerate(fields):

        value = prediction.get(field)

        with columns[index % 2]:

            st.metric(
                label=field.replace("_", " ").title(),
                value=(
                    "Not specified"
                    if value is None
                    else str(value)
                )
            )


    # ==============================================
    # JSON OUTPUT
    # ==============================================

    st.markdown("## JSON Output")

    json_data = json.dumps(
        prediction,
        indent=4,
        ensure_ascii=False
    )

    st.code(json_data, language="json")


    # ==============================================
    # SAVE JSON TO GOOGLE DRIVE
    # ==============================================

    st.markdown("### Save Your Result")

    if st.button(
        "Save JSON to Google Drive",
        use_container_width=True
    ):

        try:

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            filename = f"prediction_{timestamp}.json"

            output_path = os.path.join(
                OUTPUT_DIR,
                filename
            )

            result_data = {
                "customer_message": st.session_state.last_message,
                "prediction": prediction
            }

            with open(
                output_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    result_data,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

            st.success(
                "JSON saved successfully to Google Drive!"
            )

            st.write("Saved file location:")

            st.code(output_path)

        except Exception as error:

            st.error(
                f"Unable to save JSON: {str(error)}"
            )


    # ==============================================
    # DOWNLOAD JSON
    # ==============================================

    st.download_button(
        label="Download JSON",
        data=json_data.encode("utf-8"),
        file_name="jargon_slayer_output.json",
        mime="application/json",
        key="download_json"
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Jargon Slayer SLM | Fine-tuned Qwen2.5-1.5B-Instruct with LoRA"
)

st.caption(
    "Structured Extraction: Item | Quantity | Unit | Color | Intent"
)
