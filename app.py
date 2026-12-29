"""Bilingual (English-Urdu) chatbot with a language analyzer tab."""

import gradio as gr

from language_detection import (
    download_dataset,
    load_data,
    preprocess,
    train_model
)


# Train the language detection model once when the app starts
download_dataset()
model = train_model(*load_data("train"))


# Topics and sample answers
TOPICS = {
    "Fees": {
        "keywords": {"fee", "fees", "challan", "فیس", "چالان"},
        "English": "The fee can be paid by bank challan before the due date.",
        "Urdu": "فیس آخری تاریخ سے پہلے بینک چالان کے ذریعے جمع کروائیں۔",
        "Roman Urdu": "Fees due date se pehle bank challan se jama karwayein.",
    },
    "Exams": {
        "keywords": {"exam", "exams", "paper", "امتحان", "امتحانات", "پیپر"},
        "English": "The exam date sheet is shared on the notice board.",
        "Urdu": "امتحانات کی ڈیٹ شیٹ نوٹس بورڈ پر لگائی جاتی ہے۔",
        "Roman Urdu": "Exam date sheet notice board par lagti hai.",
    },
    "Admission": {
        "keywords": {"admission", "apply", "داخلہ", "داخلے"},
        "English": "You can apply for admission at the admission office.",
        "Urdu": "داخلے کے لیے ایڈمیشن آفس میں درخواست دیں۔",
        "Roman Urdu": "Admission ke liye admission office mein apply karein.",
    },
    "Timing": {
        "keywords": {"timing", "timings", "time", "اوقات", "وقت"},
        "English": "The university is open from 9 AM to 5 PM.",
        "Urdu": "یونیورسٹی صبح 9 سے شام 5 بجے تک کھلی ہوتی ہے۔",
        "Roman Urdu": "Office 9 AM se 5 PM tak khula hota hai.",
    },
    "Greeting": {
        "keywords": {"hi", "hello", "salam", "سلام", "ہیلو"},
        "English": "Hello! How can I help you?",
        "Urdu": "السلام علیکم! میں آپ کی کیا مدد کر سکتا ہوں؟",
        "Roman Urdu": "Salam! Main aap ki kya madad kar sakta hoon?",
    },
    "How are you": {
        "keywords": {"how", "haal", "حال", "کیسے", "kaise"},
        "English": "I am fine, thank you. How are you?",
        "Urdu": "میں ٹھیک ہوں، شکریہ۔ آپ کیسے ہیں؟",
        "Roman Urdu": "Main theek hoon, shukriya. Aap kaise hain?",
    },
}


# Default responses
FALLBACK = {
    "Roman Urdu": "Maazrat, mujhe is topic par train nahi kiya gaya. Aap fees, exams, admission ya timing ke baare mein pooch sakte hain.",
    "English": "Sorry, I am not trained on this topic. You can ask me about fees, exams, admission or timing.",
    "Urdu": "معذرت، مجھے اس موضوع پر تربیت نہیں دی گئی۔ آپ فیس، امتحانات، داخلے یا اوقات کے بارے میں پوچھ سکتے ہیں۔",
}


# Rule-based Roman Urdu detection
ROMAN_URDU = {
    "kya", "haal", "hai", "hain", "aap", "kaise", "kab",
    "mujhe", "chahiye", "kitni", "salam", "kahan", "ka", "ki"
}


def find_topic(words):
    """Find a topic using keywords."""
    for name, topic in TOPICS.items():
        if topic["keywords"] & set(words):
            return name
    return None


def respond(message, history):
    """Detect language, generate response and prepare analysis."""

    cleaned = preprocess(message)
    words = cleaned.split()

    if not words:
        raise gr.Error("Please enter some words.")

    # Detect overall language using the trained model
    scores = model.predict_proba([message])[0]

    overall = {
        str(label): float(score)
        for label, score in zip(model.classes_, scores)
    }

    language = max(overall, key=overall.get)

    # Detect individual word labels
    labels = [str(label) for label in model.predict(words)]

    # Rule-based Roman Urdu detection
    if len(ROMAN_URDU & set(words)) >= 2:
        language = "Roman Urdu"
        overall = {"Roman Urdu": 1.0}

        labels = [
            "Roman Urdu" if word in ROMAN_URDU else label
            for word, label in zip(words, labels)
        ]

    # Find topic and generate response
    topic = find_topic(words)

    reply = (
        TOPICS[topic][language]
        if topic
        else FALLBACK[language]
    )

    # Update chat history
    history = history or []

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply}
    ]

    # NLP processing details
    ngrams = model[0].build_analyzer()(message)[:15]

    steps = (
        f"Original Text: {message}\n"
        f"Cleaned Text: {cleaned}\n"
        f"Tokens: {words}\n"
        f"Character N-grams (first 15): {ngrams}\n"
        f"Matched Topic: {topic or 'None'}\n"
        f"Word Analysis: "
        + ", ".join(
            f"{name}: {labels.count(name) / len(words):.0%}"
            for name in sorted(set(labels))
        )
    )

    highlighted = [
        (word + " ", label)
        for word, label in zip(words, labels)
    ]

    return "", history, overall, highlighted, steps


# Black, charcoal grey and navy blue design
custom_css = """
/* Main application */
.gradio-container {
    background: #151922 !important;
    color: #E8EDF5 !important;
    font-family: 'Segoe UI', Arial, sans-serif !important;
    max-width: 1200px !important;
    margin: auto !important;
}

/* Main title */
#main-title {
    background: linear-gradient(120deg, #101722, #243B5A) !important;
    border: 1px solid #435A78 !important;
    border-radius: 18px !important;
    padding: 30px !important;
    text-align: center !important;
    margin-bottom: 22px !important;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3) !important;
}

#main-title h1 {
    color: #FFFFFF !important;
    font-size: 34px !important;
    font-weight: 750 !important;
    letter-spacing: 1px !important;
}

#main-title h3,
#main-title p {
    color: #C5D2E2 !important;
    font-size: 16px !important;
}

/* Main headings */
h1, h2, h3, h4 {
    color: #EDF2F8 !important;
}

/* Panels */
.gr-panel,
.gr-box,
.block {
    background: #252C37 !important;
    border: 1px solid #414D5E !important;
    border-radius: 13px !important;
}

/* Labels and normal text */
label,
.gradio-container p,
.gradio-container span {
    color: #D5DDE8 !important;
}

/* Input fields */
textarea,
input {
    background: #1B222D !important;
    color: #FFFFFF !important;
    border: 1px solid #53647A !important;
    border-radius: 10px !important;
    font-size: 16px !important;
    padding: 12px !important;
}

/* Placeholder */
textarea::placeholder,
input::placeholder {
    color: #9BAABD !important;
}

/* Buttons */
.gradio-container button {
    background: #263F61 !important;
    color: #FFFFFF !important;
    border: 1px solid #506C91 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    transition: 0.2s ease !important;
}

.gradio-container button:hover {
    background: #385779 !important;
    border-color: #7894B5 !important;
}

/* Tabs */
button[role="tab"] {
    background: #252C37 !important;
    color: #C9D4E2 !important;
    border: 1px solid #414D5E !important;
    border-radius: 9px !important;
}

button[role="tab"][aria-selected="true"] {
    background: #263F61 !important;
    color: #FFFFFF !important;
    border-color: #6B86A8 !important;
}

/* Chat messages */
.message {
    border-radius: 12px !important;
}

/* Analyzer output */
.output-markdown,
.prose {
    color: #E0E7F0 !important;
}

/* Dropdowns */
select {
    background: #1B222D !important;
    color: #FFFFFF !important;
    border: 1px solid #53647A !important;
}

/* Scrollbar */
* {
    scrollbar-color: #53647A #1B222D;
}

/* Hide footer */
footer {
    display: none !important;
}
"""


# Build the Gradio interface
with gr.Blocks(
    title="Bilingual Chatbot"
) as demo:

    # Header
    gr.Markdown(
        """
        # Bilingual Chatbot
        ### English • Urdu • Roman Urdu Language Detection
        """,
        elem_id="main-title"
    )

    gr.Markdown(
        "An NLP-based chatbot that detects language and answers university-related questions."
    )

    with gr.Tabs():

        # Chat Assistant Tab
        with gr.Tab("Chat Assistant"):

            gr.Markdown("### Welcome! Ask your question below.")

            chat = gr.Chatbot(
                label="Conversation",
                height=380
            )

            box = gr.Textbox(
                label="Enter Your Message",
                placeholder="Type in English, Urdu or Roman Urdu...",
                lines=2
            )

            with gr.Row():
                submit_btn = gr.Button(
                    "Send Message",
                    variant="primary"
                )

                clear_btn = gr.Button("Clear Chat")

            gr.Examples(
                examples=[
                    ["What is the fee?"],
                    ["امتحان کب ہیں؟"],
                    ["kya haal hai"],
                    ["How can I apply for admission?"]
                ],
                inputs=box
            )

        # Language Analyzer Tab
        with gr.Tab("Language Analyzer"):

            gr.Markdown("### Language Detection Analysis")

            overall_out = gr.Label(
                label="Detected Language"
            )

            words_out = gr.HighlightedText(
                label="Word-by-Word Analysis",
                color_map={
                    "English": "#64748B",
                    "Urdu": "#334E68",
                    "Roman Urdu": "#94A3B8"
                }
            )

            steps_out = gr.Textbox(
                label="NLP Processing Steps",
                lines=10,
                interactive=False
            )

    # Submit using Enter
    box.submit(
        respond,
        inputs=[box, chat],
        outputs=[
            box,
            chat,
            overall_out,
            words_out,
            steps_out
        ]
    )

    # Submit using button
    submit_btn.click(
        respond,
        inputs=[box, chat],
        outputs=[
            box,
            chat,
            overall_out,
            words_out,
            steps_out
        ]
    )

    # Clear chat and analyzer
    clear_btn.click(
        lambda: ([], None, None, None),
        outputs=[
            chat,
            overall_out,
            words_out,
            steps_out
        ]
    )


# Launch application
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",  # Gradio picks a free port automatically
        share=False,
        theme=gr.themes.Soft(
            primary_hue="slate",
            secondary_hue="slate",
            neutral_hue="gray"
        ),
        css=custom_css
    )