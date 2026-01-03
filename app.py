import streamlit as st

from agents.ocr_agent import OCRAgent
from agents.vlm_agent import VLMCaptionAgent
from agents.stt_agent import STTAgent
from agents.question_agent import QuestionAgent
from agents.evaluation_agent import EvaluationAgent
from utils.screen_capture import capture_screen_with_delay

# --------------------------------------------------
# Streamlit Config
# --------------------------------------------------
st.set_page_config(
    page_title="AI-Driven Automated Project Interviewer",
    layout="wide"
)

st.title("AI-Driven Automated Project Interviewer")

# --------------------------------------------------
# Session State Initialization
# --------------------------------------------------
if "captured_image" not in st.session_state:
    st.session_state.captured_image = None

if "speech_text" not in st.session_state:
    st.session_state.speech_text = None

if "spoken_answer" not in st.session_state:
    st.session_state.spoken_answer = None

if "question" not in st.session_state:
    st.session_state.question = None

if "evaluation" not in st.session_state:
    st.session_state.evaluation = None

if "recording_mode" not in st.session_state:
    st.session_state.recording_mode = None  


# Load Agents 

@st.cache_resource
def load_agents():
    return (
        OCRAgent(),
        VLMCaptionAgent(),
        STTAgent(),
        QuestionAgent(),
        EvaluationAgent()
    )

ocr_agent, vlm_agent, stt_agent, question_agent, eval_agent = load_agents()


#  One-Time Project Screen Capture

st.header("Share Project Screen")



if st.button("Capture Project Screen (5-second countdown)"):
    with st.spinner("Switch to your project window… capturing in 5 seconds"):
        image_path = capture_screen_with_delay(delay=5)
        st.session_state.captured_image = image_path

if st.session_state.captured_image:
    st.success("Project screen captured successfully")
    st.image(
        st.session_state.captured_image,
        caption="Captured Project Screen",
        use_column_width=True
    )


#Student Project Explanation

st.header("2️Student Project Explanation")

if st.session_state.captured_image:
    col1, col2 = st.columns(2)

    with col1:
        if st.button("Start Explanation Recording"):
            stt_agent.start_recording()
            st.session_state.recording_mode = "explanation"
            st.info("Recording explanation… (max 5 min)")

    with col2:
        if st.button("Stop Explanation Recording"):
            if st.session_state.recording_mode == "explanation":
                with st.spinner("Transcribing explanation…"):
                    st.session_state.speech_text = stt_agent.stop_and_transcribe(
                        max_duration=300
                    )
                    st.session_state.recording_mode = None

if st.session_state.speech_text:
    st.text_area(
        "Transcribed Explanation",
        st.session_state.speech_text,
        height=160
    )


#Generate Interview Question
st.header("3️nterview Question")

if st.session_state.captured_image and st.session_state.speech_text:
    if st.button("Generate Interview Question"):
        with st.spinner("Analyzing project and generating question…"):
            ocr_text = ocr_agent.extract(st.session_state.captured_image)
            caption = vlm_agent.caption(st.session_state.captured_image)

            st.session_state.question = question_agent.generate(
                ocr_text=ocr_text,
                caption=caption,
                speech=st.session_state.speech_text
            )

if st.session_state.question:
    st.subheader("Interview Question")
    st.write(st.session_state.question)


#Student Spoken Answer
st.header("Student Spoken Answer")

if st.session_state.question:
    col1, col2 = st.columns(2)

    with col1:
        if st.button("Start Answer Recording"):
            stt_agent.start_recording()
            st.session_state.recording_mode = "answer"
            st.info("Recording answer… (max 5 min)")

    with col2:
        if st.button("Stop Answer Recording"):
            if st.session_state.recording_mode == "answer":
                with st.spinner("Transcribing answer…"):
                    st.session_state.spoken_answer = stt_agent.stop_and_transcribe(
                        max_duration=300
                    )
                    st.session_state.recording_mode = None

if st.session_state.spoken_answer:
    st.text_area(
        "Transcribed Answer",
        st.session_state.spoken_answer,
        height=160
    )


#Interview EVALUATION 

st.header("Final Evaluation & Feedback")

if st.button("Generate Final Evaluation"):
    if not st.session_state.spoken_answer:
        st.warning("Please complete the interview before evaluation.")
    else:
        with st.spinner("Performing holistic evaluation…"):
            ocr_text = ocr_agent.extract(st.session_state.captured_image)
            vlm_caption = vlm_agent.caption(st.session_state.captured_image)

            st.session_state.evaluation = eval_agent.evaluate(
                ocr_text=ocr_text,
                vlm_caption=vlm_caption,
                explanation_text=st.session_state.speech_text,
                question=st.session_state.question,
                answer_text=st.session_state.spoken_answer
            )

if st.session_state.evaluation:
    st.subheader("Final Score & Feedback")
    st.write(st.session_state.evaluation)


# Footer

st.markdown("---")
st.caption(
    "Holistic AI Interview Evaluation"
)
