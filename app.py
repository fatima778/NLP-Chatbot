"""Bilingual (English-Urdu) chatbot with an analyzer tab."""
import gradio as gr

from language_detection import download_dataset, load_data, preprocess, train_model

# Train the language detection model once when the app starts
download_dataset()
model = train_model(*load_data("train"))

# Rule-based part: keywords and sample answers for each topic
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
FALLBACK = {
    "Roman Urdu": "Fees, exams, admission ya timing ke baare mein poochein.",
    "English": "Please ask about fees, exams, admission or timing.",
    "Urdu": "براہ کرم فیس، امتحان، داخلے یا اوقات کے بارے میں پوچھیں۔",
}


# Roman Urdu uses English letters, so a word list (rule-based) detects it
ROMAN_URDU = {"kya", "haal", "hai", "hain", "aap", "kaise", "kab", "mujhe",
              "chahiye", "kitni", "salam", "kahan", "ka", "ki"}


def find_topic(words):
    """Return the first topic that has a keyword in the message."""
    for name, topic in TOPICS.items():
        if topic["keywords"] & set(words):
            return name
    return None


def respond(message, history):
    """Reply in the detected language and prepare the analysis."""
    cleaned = preprocess(message)
    words = cleaned.split()  # tokenization
    if not words:
        raise gr.Error("Please enter some words.")

    # Language of the whole message, then of each word
    scores = model.predict_proba([message])[0]
    overall = {str(label): float(s) for label, s in zip(model.classes_, scores)}
    language = max(overall, key=overall.get)
    labels = [str(label) for label in model.predict(words)]

    # Two or more Roman Urdu words mean the message is Roman Urdu
    if len(ROMAN_URDU & set(words)) >= 2:
        language = overall = "Roman Urdu"
        labels = ["Roman Urdu" if w in ROMAN_URDU else l for w, l in zip(words, labels)]

    topic = find_topic(words)
    reply = TOPICS[topic][language] if topic else FALLBACK[language]
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": reply}]

    ngrams = model[0].build_analyzer()(message)[:15]
    steps = (f"Original: {message}\nCleaned: {cleaned}\nTokens: {words}\n"
             f"Character n-grams (first 15): {ngrams}\n"
             f"Matched topic: {topic or 'None'}\n"
             f"Words: " + ", ".join(f"{name} {labels.count(name) / len(words):.0%}"
                               for name in sorted(set(labels))))
    highlighted = [(word + " ", label) for word, label in zip(words, labels)]
    return "", history, overall, highlighted, steps


with gr.Blocks(title="Bilingual Chatbot") as demo:
    gr.Markdown("# Bilingual Chatbot (English / اردو)\nSample answers only.")
    with gr.Tab("Chat"):
        chat = gr.Chatbot(label="Chat")
        box = gr.Textbox(label="Your question", placeholder="Type and press Enter")
        gr.Examples([["What is the fee?"], ["امتحان کب ہیں؟"], ["kya haal hai"]], inputs=box)
    with gr.Tab("Analyzer"):
        overall_out = gr.Label(label="Overall language")
        words_out = gr.HighlightedText(
            label="Word by word", color_map={"English": "blue", "Urdu": "green", "Roman Urdu": "orange"})
        steps_out = gr.Textbox(label="Processing steps", lines=8)
    box.submit(respond, [box, chat], [box, chat, overall_out, words_out, steps_out])

if __name__ == "__main__":
    demo.launch(share=True)
