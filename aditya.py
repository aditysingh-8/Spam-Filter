"""
SMS Spam Filter using Naive Bayes
Streamlit version of the original Jupyter Notebook.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import random
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay, RocCurveDisplay
)

# ---------------------------------------------------------
# 1. Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="SMS Spam Filter",
    page_icon="📩",
    layout="wide"
)

SEED = 42


# ---------------------------------------------------------
# 2. Create the same synthetic dataset as the notebook
# ---------------------------------------------------------
@st.cache_data
def create_dataset():
    random.seed(SEED)
    np.random.seed(SEED)

    ham_templates = [
        "Hi {name}, are we meeting at {time} today?",
        "Please send me the {thing} when you get time.",
        "Your class starts at {time} in room {room}.",
        "I will call you after {time}.",
        "Can you share the notes for {subject}?",
        "The meeting has been moved to {time}.",
        "Thanks for helping me with the {thing}.",
        "I am on my way and will reach in {minutes} minutes.",
        "Please remind me about the {event} tomorrow.",
        "Are you coming to college today {name}?"
    ]

    spam_templates = [
        "Congratulations! You have won a {prize}. Claim now at {link}.",
        "URGENT: Your number is selected for a free {prize}. Reply WIN.",
        "Get {discount}% discount on your next purchase. Offer ends today!",
        "You are a lucky winner. Claim your cash reward now.",
        "Exclusive offer! Get a free gift. Click {link} to claim.",
        "Your reward is waiting. Send CLAIM to receive your prize.",
        "Limited time deal: win a {prize} today. Act now!",
        "Congratulations dear customer, claim your bonus now at {link}."
    ]

    names = ["Aman", "Riya", "Neha", "Rahul", "Karan", "Priya", "Sam"]
    times = ["9 AM", "10:30 AM", "2 PM", "5 PM", "6 PM"]
    things = ["assignment", "document", "photo", "file", "notes"]
    subjects = ["Python", "Maths", "English", "Computer Science"]
    events = ["test", "class", "meeting", "submission"]
    prizes = ["smartphone", "gift voucher", "cash prize", "holiday package"]
    links = ["example.com", "offer.example", "claim.example"]

    def make_ham():
        template = random.choice(ham_templates)
        return template.format(
            name=random.choice(names),
            time=random.choice(times),
            thing=random.choice(things),
            room=random.randint(101, 305),
            subject=random.choice(subjects),
            minutes=random.choice([5, 10, 15, 20]),
            event=random.choice(events)
        )

    def make_spam():
        template = random.choice(spam_templates)
        return template.format(
            prize=random.choice(prizes),
            link=random.choice(links),
            discount=random.choice([20, 30, 40, 50, 70])
        )

    n_ham = 1600
    n_spam = 400
    messages = [make_ham() for _ in range(n_ham)] + [make_spam() for _ in range(n_spam)]
    labels = ["ham"] * n_ham + ["spam"] * n_spam

    combined = list(zip(messages, labels))
    random.shuffle(combined)
    messages, labels = zip(*combined)

    return pd.DataFrame({"message": messages, "label": labels})


# ---------------------------------------------------------
# 3. Train and evaluate model
# ---------------------------------------------------------
@st.cache_resource
def train_model():
    df = create_dataset()
    X = df["message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1
        )),
        ("naive_bayes", MultinomialNB())
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    spam_index = list(model.named_steps["naive_bayes"].classes_).index("spam")
    y_prob = model.predict_proba(X_test)[:, spam_index]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (spam)": precision_score(y_test, y_pred, pos_label="spam", zero_division=0),
        "Recall (spam)": recall_score(y_test, y_pred, pos_label="spam", zero_division=0),
        "F1-score (spam)": f1_score(y_test, y_pred, pos_label="spam", zero_division=0),
        "ROC-AUC": roc_auc_score((y_test == "spam").astype(int), y_prob)
    }

    results = pd.DataFrame({
        "message": X_test.values,
        "actual": y_test.values,
        "predicted": y_pred
    })

    return df, model, X_train, X_test, y_train, y_test, y_pred, y_prob, metrics, results


df, model, X_train, X_test, y_train, y_test, y_pred, y_prob, metrics, results = train_model()


# ---------------------------------------------------------
# 4. Sidebar navigation
# ---------------------------------------------------------
st.sidebar.title("📩 SMS Spam Filter")
page = st.sidebar.radio(
    "Navigate",
    ["Home", "Dataset", "Model & Evaluation", "Test Your SMS", "About Project"], index=3
)

st.sidebar.info("Model: TF-IDF + Multinomial Naive Bayes")


# ---------------------------------------------------------
# 5. Home
# ---------------------------------------------------------
if page == "Home":
    st.title("📩 SMS Spam Filter")
    st.subheader("Machine Learning Mini Project")
    st.write(
        "This application checks an SMS message and predicts whether it is "
        "**SPAM** or **NOT SPAM (HAM)** using a Naive Bayes machine-learning model."
    )

    st.warning(
        "Learning-project limitation: this app uses a synthetic dataset generated "
        "inside the code. It demonstrates the ML workflow but is not a real-world "
        "spam detector and its predictions are not a guarantee."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Total messages", f"{len(df):,}")
    col2.metric("Training messages", f"{len(X_train):,}")
    col3.metric("Testing messages", f"{len(X_test):,}")

    st.markdown("### How the project works")
    st.markdown(
        """
        1. **Dataset creation:** creates sample ham and spam SMS messages.
        2. **Text processing:** TF-IDF converts text into numerical features.
        3. **Model training:** Multinomial Naive Bayes learns message patterns.
        4. **Evaluation:** checks accuracy, precision, recall, F1-score and ROC-AUC.
        5. **Prediction:** you enter an SMS and the model classifies it.
        """
    )


# ---------------------------------------------------------
# 6. Dataset page
# ---------------------------------------------------------
elif page == "Dataset":
    st.title("📊 Dataset Exploration")
    st.write("The project creates 2,000 synthetic messages: 1,600 ham and 400 spam.")

    st.markdown("### Sample messages")
    st.dataframe(df.head(15), use_container_width=True)

    st.markdown("### Class counts")
    counts = df["label"].value_counts().reindex(["ham", "spam"])
    col1, col2 = st.columns(2)
    col1.metric("Ham messages", int(counts["ham"]))
    col2.metric("Spam messages", int(counts["spam"]))

    fig, ax = plt.subplots()
    counts.plot(kind="bar", rot=0, ax=ax)
    ax.set_title("Number of Ham and Spam Messages")
    ax.set_xlabel("Message class")
    ax.set_ylabel("Number of messages")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Dataset information")
    st.write("Dataset shape:", df.shape)
    st.write("Missing values:")
    st.dataframe(df.isnull().sum().rename("Missing values"), use_container_width=True)
    st.write("Class proportions:")
    st.dataframe(df["label"].value_counts(normalize=True).round(3).rename("Proportion"))


# ---------------------------------------------------------
# 7. Model and evaluation page
# ---------------------------------------------------------
elif page == "Model & Evaluation":
    st.title("🤖 Model Training & Evaluation")
    st.success("Model training completed successfully.")

    st.markdown("### Model pipeline")
    st.code(
        'SMS text → TF-IDF Vectorizer → Multinomial Naive Bayes → Spam / Ham',
        language="text"
    )

    st.markdown("### Evaluation metrics")
    metric_cols = st.columns(5)
    for col, (name, score) in zip(metric_cols, metrics.items()):
        col.metric(name, f"{score:.2%}")

    st.markdown("### Confusion matrix")
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ham", "Spam"])
    disp.plot(cmap="Blues", values_format="d", ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Classification report")
    report = classification_report(
        y_test, y_pred, labels=["ham", "spam"], zero_division=0, output_dict=True
    )
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

    st.markdown("### ROC curve")
    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(
        (y_test == "spam").astype(int), y_prob, name="Naive Bayes", ax=ax
    )
    ax.set_title("ROC Curve – SMS Spam Filter")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Test-set predictions")
    st.dataframe(results.head(15), use_container_width=True)


# ---------------------------------------------------------
# 8. Test your own SMS page
# ---------------------------------------------------------
elif page == "Test Your SMS":
    st.title("🔍 Test Your SMS")
    st.write("Enter or paste a message below. The model will predict its category.")

    message = st.text_area(
        "Enter SMS message",
        placeholder="Example: Congratulations! You won a free gift voucher. Claim now!",
        height=130
    )

    if st.button("Check Message", type="primary"):
        if not message.strip():
            st.warning("Please enter an SMS message first.")
        else:
            prediction = model.predict([message])[0]
            probabilities = model.predict_proba([message])[0]
            classes = list(model.named_steps["naive_bayes"].classes_)
            spam_probability = probabilities[classes.index("spam")]

            if prediction == "spam":
                st.error("🚨 Prediction: SPAM")
            else:
                st.success("✅ Prediction: NOT SPAM (HAM)")

            st.metric("Estimated spam probability", f"{spam_probability:.2%}")
            st.progress(float(spam_probability))
            st.caption(
                "This is a model estimate based on synthetic training data, "
                "not a guarantee that a message is safe."
            )


# ---------------------------------------------------------
# 9. About project page
# ---------------------------------------------------------
elif page == "About Project":
    st.title("📚 About This Project")
    st.markdown(
        """
        **Objective:** Classify SMS messages as spam or not spam.

        **Algorithm:** Multinomial Naive Bayes.

        **Text representation:** TF-IDF (Term Frequency–Inverse Document Frequency).

        **Dataset:** Synthetic teaching dataset generated with a fixed random seed (42).

        **Important terms:**
        - **Spam:** An unwanted promotional or suspicious message.
        - **Ham:** A normal, legitimate message.
        - **TF-IDF:** Converts text into numerical values based on word importance.
        - **Naive Bayes:** A probability-based classification algorithm.
        - **Precision:** Of the messages predicted as spam, how many were actually spam?
        - **Recall:** Of all actual spam messages, how many did the model find?
        - **F1-score:** A balance between precision and recall.
        - **Confusion matrix:** A table showing correct and incorrect predictions.

        **Limitation:** Since the dataset is generated from templates, the model may
        not perform well on real SMS messages. A real deployment should be trained
        and tested on a genuine, appropriately licensed SMS dataset.
        """
    )

    st.markdown("### Save the trained model")
    if st.button("Download trained model"):
        model_bytes = None
        import io
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        model_bytes = buffer.getvalue()
        st.download_button(
            "Click to download sms_spam_filter_model.joblib",
            data=model_bytes,
            file_name="sms_spam_filter_model.joblib",
            mime="application/octet-stream"
        )

st.sidebar.caption("Educational demonstration • Naive Bayes")
