# -*- coding: utf-8 -*-
"""
NLP project — YouTube spam comment classifier (Eminem / Love The Way You Lie).

Dataset: UCI YouTube Spam Collection, file Youtube04-Eminem.csv
Model: Bag of words + TF-IDF + Multinomial Naive Bayes

The steps follow the assignment order:
1. Load the CSV into pandas
2. Explore the data (only CONTENT and CLASS are used)
3. Clean the text with NLTK, then CountVectorizer.fit_transform()
4. Show the count-vector shape and a few features
5. Downscale those counts with TF-IDF and show the result
6. Shuffle with DataFrame.sample(frac=1)
7. Split 75% / 25% with pandas (not train_test_split)
8. Fit a Naive Bayes classifier
9. 5-fold cross-validation on the training set
10. Confusion matrix and accuracy on the test set
11. Classify 6 brand-new comments (4 legitimate, 2 spam)
"""

import html
import os
import re
import string
import sys

# Windows consoles default to cp1252, and the comments contain
# characters such as accents and the YouTube BOM mark.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import nltk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Youtube04-Eminem.csv")

# Fixed seed so the shuffle (and therefore the scores) stay the same
# every time the script is presented.
RANDOM_STATE = 42

# Filled once in main(), after the NLTK data is available.
STOP_WORDS = None
STEMMER = None


def ensure_nltk_data():
    """Download the NLTK resources used for tokenization and stop words."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def preprocess(text):
    """
    Prepare one comment with the NLTK steps from the language
    pre-processing lab: lower case, tokenize, drop stop words and
    punctuation, then stem.

    HTML leftovers and links are normalized first, because the raw
    YouTube export still contains tags such as <br /> and entities
    such as &#39;. Links are replaced by the token "url" so the
    classifier can learn that a link is a spam signal instead of
    treating every address as a different random word.
    """
    text = html.unescape(str(text))
    text = text.replace("\ufeff", " ")
    text = re.sub(r"<[^>]+>", " ", text)
    # Full links (http, www) and short spam domains such as "adf.ly /KlD3Y",
    # which have no scheme. Both become the single token "url".
    text = re.sub(
        r"https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:ly|com|net|org|biz|info)\b(?:\s*/\s*\S+)?",
        " url ",
        text,
        flags=re.IGNORECASE,
    )
    text = text.lower()

    tokens = word_tokenize(text)

    cleaned = []
    for token in tokens:
        if token in STOP_WORDS or token in string.punctuation:
            continue
        if not token.isalpha():
            continue
        cleaned.append(STEMMER.stem(token))
    return " ".join(cleaned)


def print_header(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main():
    global STOP_WORDS, STEMMER
    ensure_nltk_data()
    STOP_WORDS = set(stopwords.words("english"))
    STEMMER = PorterStemmer()

    # ------------------------------------------------------------------
    # 1. Load the file into a pandas DataFrame
    # ------------------------------------------------------------------
    print_header("1. Load the data")
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    print("File:", DATA_PATH)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))

    # ------------------------------------------------------------------
    # 2. Basic exploration
    # The classifier only needs the comment text and its label.
    # COMMENT_ID, AUTHOR and DATE identify the post, they are not
    # words, so they are not bag-of-words features.
    # CLASS: 0 = legitimate comment, 1 = spam (UCI coding).
    # ------------------------------------------------------------------
    print_header("2. Data exploration")
    print("\nFirst 5 rows (all columns):")
    print(df.head().to_string(index=False))

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values per column:")
    print(df.isna().sum().to_string())

    print("\nColumns kept for the model: CONTENT (text), CLASS (label)")
    print("Columns left out: COMMENT_ID, AUTHOR, DATE")

    class_counts = df["CLASS"].value_counts().sort_index()
    print("\nClass balance:")
    print("  0 legitimate:", int(class_counts.get(0, 0)))
    print("  1 spam      :", int(class_counts.get(1, 0)))
    print(
        "  spam share  : {:.1f}%".format(
            100 * class_counts.get(1, 0) / len(df)
        )
    )
    # Visualization 1: Distribution of legitimate and spam comments
    plt.figure(figsize=(7, 5))
    plt.bar(["Legitimate", "Spam"], class_counts.values,
            color=["steelblue", "orange"])
    plt.title("YouTube Comment Distribution")
    plt.xlabel("Comment Class")
    plt.ylabel("Number of Comments")
    plt.tight_layout()
    plt.show()
    print("\nDuplicate CONTENT values:", int(df["CONTENT"].duplicated().sum()))
    print("Duplicate COMMENT_ID values:", int(df["COMMENT_ID"].duplicated().sum()))

    lengths = df["CONTENT"].astype(str).str.len()
    print("\nComment length in characters:")
    print(lengths.describe().round(1).to_string())
    print("\nMean length by class:")
    mean_lengths = df.assign(length=lengths).groupby("CLASS")["length"].mean()
    print(mean_lengths.round(1).to_string())
    # Visualization 2: Average comment length by class
    plt.figure(figsize=(7, 5))
    plt.bar(["Legitimate", "Spam"], mean_lengths.values,
            color=["steelblue", "orange"])
    plt.title("Average Comment Length by Class")
    plt.xlabel("Comment Class")
    plt.ylabel("Average Number of Characters")
    plt.tight_layout()
    plt.show()
    print("\nExample of a legitimate comment (CLASS 0):")
    print(df.loc[df["CLASS"] == 0, "CONTENT"].iloc[0])
    print("\nExample of a spam comment (CLASS 1):")
    print(df.loc[df["CLASS"] == 1, "CONTENT"].iloc[0])

    link_mask = df["CONTENT"].astype(str).str.contains(
        r"https?://|www\.|\b[a-z0-9-]+\.(?:ly|com|net|org|biz|info)\b",
        case=False,
        regex=True,
    )
    print("\nComments that contain a URL:")
    for label, name in [(0, "legitimate"), (1, "spam")]:
        group = df["CLASS"] == label
        print(
            "  {}: {} / {}".format(
                name, int((link_mask & group).sum()), int(group.sum())
            )
        )

    # ------------------------------------------------------------------
    # 3. NLTK preprocessing, then bag of words
    # ------------------------------------------------------------------
    print_header("3. NLTK preprocessing + CountVectorizer")
    df["CLEAN_CONTENT"] = df["CONTENT"].apply(preprocess)

    empty_clean = df["CLEAN_CONTENT"].str.strip() == ""
    print("Comments that are empty after cleaning:", int(empty_clean.sum()))
    if empty_clean.any():
        print("Those raw comments had no usable word left (emoji, punctuation, or a number):")
        for raw in df.loc[empty_clean, "CONTENT"]:
            print("  -", repr(raw))
    print("\nBefore / after cleaning (first spam comment):")
    spam_row = df.index[df["CLASS"] == 1][0]
    print("RAW  :", df.loc[spam_row, "CONTENT"][:300])
    print("CLEAN:", df.loc[spam_row, "CLEAN_CONTENT"])

    # Assignment: use count_vectorizer.fit_transform()
    count_vectorizer = CountVectorizer()
    X_counts = count_vectorizer.fit_transform(df["CLEAN_CONTENT"])

    # ------------------------------------------------------------------
    # 4. Highlights of the initial features (word counts)
    # ------------------------------------------------------------------
    print_header("4. Initial features (bag of words)")
    print("Shape (comments, vocabulary words):", X_counts.shape)
    print("Vocabulary size:", len(count_vectorizer.vocabulary_))
    nonzero = X_counts.nnz
    total_cells = X_counts.shape[0] * X_counts.shape[1]
    print("Stored word counts (non-zero cells):", nonzero)
    print("Sparsity: {:.2f}% of the matrix is zero".format(100 * (1 - nonzero / total_cells)))
    feature_names = count_vectorizer.get_feature_names_out()
    print("First 20 feature names:", list(feature_names[:20]))

    demo_row = X_counts.getrow(spam_row)
    demo_tokens = sorted(
        zip(feature_names[demo_row.indices], demo_row.data),
        key=lambda item: -item[1],
    )
    print("Non-zero counts for the spam example above:")
    print([(word, int(count)) for word, count in demo_tokens[:12]])

    # ------------------------------------------------------------------
    # 5. Downscale the counts with TF-IDF
    # Shape stays the same. TF-IDF changes the weights:
    # a word used in almost every comment (song, love) is scaled down,
    # a word used in few comments keeps a higher weight.
    # ------------------------------------------------------------------
    print_header("5. TF-IDF features")
    tfidf_transformer = TfidfTransformer()
    X_tfidf = tfidf_transformer.fit_transform(X_counts)

    print("Shape after TF-IDF (same dimensions, new weights):", X_tfidf.shape)
    tfidf_values = X_tfidf.data
    print("TF-IDF weight min / mean / max: {:.4f} / {:.4f} / {:.4f}".format(
        tfidf_values.min(), tfidf_values.mean(), tfidf_values.max()
    ))

    demo_tfidf = X_tfidf.getrow(spam_row)
    demo_weights = sorted(
        zip(feature_names[demo_tfidf.indices], demo_tfidf.data),
        key=lambda item: -item[1],
    )
    print("TF-IDF weights for the same spam example:")
    print([(word, round(float(weight), 4)) for word, weight in demo_weights[:12]])

    # ------------------------------------------------------------------
    # 6. Shuffle with pandas.sample(frac=1)
    # The class column stays on the same row as its features.
    # ------------------------------------------------------------------
    print_header("6. Shuffle with pandas.sample(frac=1)")
    features = pd.DataFrame(X_tfidf.toarray(), columns=feature_names)
    dataset = features.copy()
    dataset["CLASS"] = df["CLASS"].to_numpy()

    shuffled = dataset.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    print("Shape after shuffle:", shuffled.shape)
    print("First labels after shuffle:", shuffled["CLASS"].head(10).tolist())

    # ------------------------------------------------------------------
    # 7. 75% train / 25% test, with pandas only (no train_test_split)
    # ------------------------------------------------------------------
    print_header("7. Pandas split 75% train / 25% test")
    train_size = int(len(shuffled) * 0.75)
    train_set = shuffled.iloc[:train_size]
    test_set = shuffled.iloc[train_size:]

    X_train = train_set.drop(columns=["CLASS"])
    y_train = train_set["CLASS"]
    X_test = test_set.drop(columns=["CLASS"])
    y_test = test_set["CLASS"]

    print("Train rows:", X_train.shape[0], " Test rows:", X_test.shape[0])
    print("Train features shape:", X_train.shape)
    print("Test features shape:", X_test.shape)
    print("Train class counts:\n", y_train.value_counts().sort_index().to_string())
    print("Test class counts:\n", y_test.value_counts().sort_index().to_string())

    # ------------------------------------------------------------------
    # 8. Fit Multinomial Naive Bayes
    # MultinomialNB is the Naive Bayes variant made for word counts
    # and TF-IDF weights (the usual spam-filter model). GaussianNB
    # from the numeric lab expects continuous measurements, not a
    # vocabulary of word weights.
    # ------------------------------------------------------------------
    print_header("8. Fit Naive Bayes")
    classifier = MultinomialNB()
    classifier.fit(X_train, y_train)
    print("Classifier:", classifier)
    print("Classes learned:", classifier.classes_.tolist())

    # ------------------------------------------------------------------
    # 9. 5-fold cross-validation on the training data only
    # cross_val_score clones the classifier, so the model fitted in
    # step 8 stays trained on the full training set for step 10.
    # ------------------------------------------------------------------
    print_header("9. 5-fold cross-validation (training data)")
    fold_scores = cross_val_score(
        classifier, X_train, y_train, cv=5, scoring="accuracy"
    )
    print("Accuracy of each fold:", np.round(fold_scores, 4))
    print("Mean accuracy: {:.4f} ({:.2f}%)".format(
        fold_scores.mean(), 100 * fold_scores.mean()
    ))
    # Visualization 3: Cross-validation accuracy
    plt.figure(figsize=(8, 5))
    plt.bar(range(1, 6), fold_scores * 100, color="steelblue")
    plt.axhline(y=fold_scores.mean() * 100,
                color="red", linestyle="--",
                label="Mean accuracy")
    plt.title("5-Fold Cross-Validation Accuracy")
    plt.xlabel("Fold")
    plt.ylabel("Accuracy (%)")
    plt.xticks(range(1, 6))
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.show()
    # ------------------------------------------------------------------
    # 10. Test set: confusion matrix and accuracy
    # Matrix layout (labels 0 then 1):
    #                 predicted 0    predicted 1
    #   actual 0         TN             FP
    #   actual 1         FN             TP
    # ------------------------------------------------------------------
    print_header("10. Test the model")
    y_pred = classifier.predict(X_test)
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    accuracy = accuracy_score(y_test, y_pred)

    print("Confusion matrix [rows = actual 0, 1 | cols = predicted 0, 1]:")
    print(matrix)
    true_negative, false_positive = matrix[0]
    false_negative, true_positive = matrix[1]
    # Visualization 4: Confusion matrix
    plt.figure(figsize=(7, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Legitimate", "Spam"]
    ).plot(cmap="Blues", ax=plt.gca())
    plt.title("YouTube Spam Classifier - Confusion Matrix")
    plt.tight_layout()
    plt.show()
    print("Legitimate comments correctly kept (TN):", int(true_negative))
    print("Legitimate comments flagged as spam (FP):", int(false_positive))
    print("Spam comments missed (FN):", int(false_negative))
    print("Spam comments caught (TP):", int(true_positive))
    print("Test accuracy: {:.4f} ({:.2f}%)".format(accuracy, 100 * accuracy))

    spam_strength = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    top_spam = np.argsort(spam_strength)[-10:][::-1]
    top_legit = np.argsort(spam_strength)[:10]
    print("\nWords that push a comment toward spam:")
    print([feature_names[i] for i in top_spam])
    print("Words that push a comment toward legitimate:")
    print([feature_names[i] for i in top_legit])

    # ------------------------------------------------------------------
    # 11. Six new comments: 4 legitimate, 2 spam
    # transform() reuses the vocabulary and the IDF weights already
    # learned. fit_transform() here would rebuild them and break the model.
    # ------------------------------------------------------------------
    print_header("11. Six new comments")
    new_comments = [
        ("legitimate", "Eminem and Rihanna sound perfect together. I love this song."),
        ("legitimate", "Love The Way You Lie is still one of the best songs ever."),
        ("legitimate", "Watching this in 2026 and the song never gets old."),
        ("legitimate", "The story in this video is powerful and the beat is incredible."),
        ("spam", "Check out my rapping video and subscribe to my channel http://bit.ly/free-views-now"),
        ("spam", "Help me get subscribers, visit www.fastcash-prize.biz and follow my channel."),
    ]

    cleaned_new = [preprocess(text) for _, text in new_comments]
    X_new_counts = count_vectorizer.transform(cleaned_new)
    X_new = tfidf_transformer.transform(X_new_counts)
    # Same column names as the training frame, so predict() does not warn.
    X_new_frame = pd.DataFrame(X_new.toarray(), columns=feature_names)
    new_pred = classifier.predict(X_new_frame)
    new_proba = classifier.predict_proba(X_new_frame)

    label_name = {0: "legitimate", 1: "spam"}
    correct = 0
    for index, ((expected, text), prediction) in enumerate(zip(new_comments, new_pred)):
        predicted_name = label_name[int(prediction)]
        spam_probability = float(new_proba[index][1])
        match = predicted_name == expected
        correct += int(match)
        print("\nExpected   :", expected)
        print("Predicted  :", predicted_name, "(spam probability {:.1f}%)".format(100 * spam_probability))
        print("Match      :", "yes" if match else "NO")
        print("Comment    :", text)
        print("Cleaned    :", cleaned_new[index])
    print("\nNew comments classified correctly: {}/{}".format(correct, len(new_comments)))
    # ------------------------------------------------------------------
    # Additional comment testing
    # ------------------------------------------------------------------
    print_header("11B. Additional comment testing")
    
    additional_comments = [
        ("legitimate", "Eminem's lyrics are still meaningful after all these years."),
        ("legitimate", "Rihanna's voice makes this song unforgettable."),
        ("legitimate", "This video deserves millions of views."),
        ("legitimate", "I subscribed to Eminem's official channel years ago."),
        ("spam", "Subscribe to my channel and get 1,000 free followers!"),
        ("spam", "Earn money from home. Visit my profile for details!"),
    ]
    
    cleaned_additional = [preprocess(text) for _, text in additional_comments]
    
    X_additional_counts = count_vectorizer.transform(cleaned_additional)
    X_additional = tfidf_transformer.transform(X_additional_counts)
    
    X_additional_frame = pd.DataFrame(
        X_additional.toarray(), columns=feature_names
    )
    
    additional_pred = classifier.predict(X_additional_frame)
    additional_proba = classifier.predict_proba(X_additional_frame)
    
    additional_correct = 0
    
    for index, ((expected, text), prediction) in enumerate(
        zip(additional_comments, additional_pred)
    ):
        predicted_name = label_name[int(prediction)]
        spam_probability = float(additional_proba[index][1])
        match = predicted_name == expected
        additional_correct += int(match)
    
        print("\nExpected   :", expected)
        print("Predicted  :", predicted_name)
        print("Spam probability: {:.1f}%".format(100 * spam_probability))
        print("Match      :", "yes" if match else "NO")
        print("Comment    :", text)
        print("Cleaned    :", cleaned_additional[index])
    
    additional_accuracy = additional_correct / len(additional_comments) * 100
    
    print("\nAdditional comments classified correctly: {}/{}".format(
        additional_correct, len(additional_comments)
    ))
    print("Additional testing accuracy: {:.2f}%".format(additional_accuracy))
    # ------------------------------------------------------------------
    # 12. Conclusions
    # ------------------------------------------------------------------
    print_header("12. Conclusions")
    print(
        "The Eminem file has {} comments "
        "({} legitimate, {} spam).".format(
            len(df), int(class_counts.get(0, 0)), int(class_counts.get(1, 0))
        )
    )
    print(
        "After NLTK cleaning, the bag of words has {} comments and {} words. "
        "TF-IDF keeps that same shape and only rescales the weights.".format(
            X_tfidf.shape[0], X_tfidf.shape[1]
        )
    )
    print(
        "5-fold mean accuracy on the training set: {:.2f}%.".format(100 * fold_scores.mean())
    )
    print(
        "Held-out test accuracy: {:.2f}% "
        "({} spam caught, {} legitimate comments wrongly blocked, {} spam missed).".format(
            100 * accuracy,
            int(true_positive),
            int(false_positive),
            int(false_negative),
        )
    )
    print(
        "On the 6 comments written for this demo, the model got {}/{}.".format(
            correct, len(new_comments)
        )
    )
    print(
        "Spam comments in this file are usually self-promotion "
        "(a channel, a subscribe request, or a link). Legitimate comments talk about "
        "Eminem, Rihanna, and the song. The two word lists above are the model's version of that split."
    )
    print("On the 6 additional comments, the model got {}/{} ({:.2f}%).".format(
    additional_correct, len(additional_comments), additional_accuracy
    ))
    
    total_correct = correct + additional_correct
    total_comments = len(new_comments) + len(additional_comments)
    
    print("Combined comment testing: {}/{} ({:.2f}%).".format(
        total_correct, total_comments,
        total_correct / total_comments * 100
    ))
    
    print("Legitimate comments containing words such as subscribe and channel "
          "may be incorrectly classified as spam.")

if __name__ == "__main__":
    main()