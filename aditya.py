"""
SMS Spam Filter using Naive Bayes
Streamlit version of the original Jupyter Notebook.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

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


# ---------------------------------------------------------
# 2. Load train, validation and test data from CSV files
# ---------------------------------------------------------
DATA_DIR = Path(__file__).parent


@st.cache_data
def load_data():
    return tuple(
        pd.read_csv(DATA_DIR / f"{name}.csv")
        for name in ("train", "validation", "test")
    )


# ---------------------------------------------------------
# 3. Train and evaluate model
# ---------------------------------------------------------
@st.cache_resource
def train_model():
    train_df, val_df, test_df = load_data()
    df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    X_train, y_train = train_df["message"], train_df["label"]
    X_val, y_val = val_df["message"], val_df["label"]
    X_test, y_test = test_df["message"], test_df["label"]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True)),
        ("naive_bayes", MultinomialNB(alpha=0.1))  # chosen on validation data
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

    val_pred = model.predict(X_val)
    val_metrics = {
        "Accuracy": accuracy_score(y_val, val_pred),
        "Precision (spam)": precision_score(y_val, val_pred, pos_label="spam", zero_division=0),
        "Recall (spam)": recall_score(y_val, val_pred, pos_label="spam", zero_division=0),
        "F1-score (spam)": f1_score(y_val, val_pred, pos_label="spam", zero_division=0),
    }

    results = pd.DataFrame({
        "message": X_test.values,
        "actual": y_test.values,
        "predicted": y_pred
    })

    return df, model, X_train, X_test, y_train, y_test, y_pred, y_prob, metrics, results, X_val, val_metrics


df, model, X_train, X_test, y_train, y_test, y_pred, y_prob, metrics, results, X_val, val_metrics = train_model()


# ---------------------------------------------------------
# 4. Sidebar navigation
# ---------------------------------------------------------
st.sidebar.title("📩 SMS Spam Filter")
page = st.sidebar.radio(
    "Navigate",
    ["Home", "Dataset", "Model & Evaluation", "Test Your SMS", "About Project"]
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
        "Learning-project limitation: the model is trained on the English SMS Spam "
        "Collection. New kinds of spam or other languages may be misclassified."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total messages", f"{len(df):,}")
    col2.metric("Training messages", f"{len(X_train):,}")
    col3.metric("Validation messages", f"{len(X_val):,}")
    col4.metric("Testing messages", f"{len(X_test):,}")

    st.markdown("### How the project works")
    st.markdown(
        """
        1. **Dataset:** loads train, validation and test CSV files.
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
    st.write(f"{len(df):,} unique real SMS messages: {len(X_train)} train, {len(X_val)} validation, {len(X_test)} test.")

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

    st.markdown("### Validation metrics")
    for col, (name, score) in zip(st.columns(4), val_metrics.items()):
        col.metric(name, f"{score:.2%}")

    st.markdown("### Test metrics")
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
                "This is a model estimate, "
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

        **Dataset:** SMS Spam Collection (UCI), duplicates removed, split 70/15/15 into train, validation and test CSVs.

        **Important terms:**
        - **Spam:** An unwanted promotional or suspicious message.
        - **Ham:** A normal, legitimate message.
        - **TF-IDF:** Converts text into numerical values based on word importance.
        - **Naive Bayes:** A probability-based classification algorithm.
        - **Precision:** Of the messages predicted as spam, how many were actually spam?
        - **Recall:** Of all actual spam messages, how many did the model find?
        - **F1-score:** A balance between precision and recall.
        - **Confusion matrix:** A table showing correct and incorrect predictions.

        **Limitation:** The data is mostly older English SMS, so the model may
        miss newer scams and messages in Hindi or Hinglish.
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
