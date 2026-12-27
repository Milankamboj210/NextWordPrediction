
import streamlit as st
from predict import NextWordPredictor


st.set_page_config(
    page_title="NextWord AI",
    page_icon="✍️",
    layout="centered"
)


@st.cache_resource
def load_predictor():
    return NextWordPredictor()


st.title("NextWord AI")
st.subheader("LSTM-Based Next Word Prediction")

st.write(
    "Enter a sentence or phrase and let the model suggest "
    "the most probable next words."
)

st.info(
    "This model is trained on Shakespeare's Hamlet. "
    "Predictions may be less accurate for modern English."
)

try:
    predictor = load_predictor()
    st.success("Prediction model loaded successfully.")

    user_input = st.text_area(
        "Enter your text",
        placeholder="To be or not to...",
        height=120
    )

    top_k = st.slider(
        "Number of suggestions",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Predict Next Word", type="primary"):
        if not user_input.strip():
            st.warning("Please enter some text first.")
        else:
            try:
                predictions = predictor.predict(
                    user_input,
                    top_k=top_k
                )

                if predictions:
                    st.subheader("Suggested Next Words")

                    for rank, prediction in enumerate(predictions, start=1):
                        word = prediction["word"]
                        probability = prediction["probability"]

                        st.markdown(
                            f"**{rank}. {word}**"
                        )

                        st.progress(
                            min(probability, 1.0),
                            text=f"{probability:.2%} probability"
                        )
                else:
                    st.warning("No valid predictions were generated.")

            except ValueError as error:
                st.warning(str(error))

except Exception as error:
    st.error("The prediction model could not be loaded.")
    st.exception(error)


st.divider()

st.caption(
    "Built with Python, TensorFlow, LSTM and Streamlit."
)
