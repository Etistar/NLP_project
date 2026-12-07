"""Repeat the evaluation with text features fitted inside each training split."""

import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

import youtube_spam_classifier as project


def main():
    project.ensure_nltk_data()
    project.STOP_WORDS = set(stopwords.words("english"))
    project.STEMMER = PorterStemmer()

    comments = pd.read_csv(project.DATA_PATH, usecols=["CONTENT", "CLASS"])
    comments = comments.sample(frac=1, random_state=project.RANDOM_STATE)
    split_at = int(len(comments) * 0.75)
    train = comments.iloc[:split_at]
    test = comments.iloc[split_at:]

    # The pipeline relearns the vocabulary and IDF weights in each fold.
    model = make_pipeline(
        CountVectorizer(preprocessor=project.preprocess),
        TfidfTransformer(),
        MultinomialNB(),
    )
    scores = cross_val_score(model, train["CONTENT"], train["CLASS"], cv=5)
    model.fit(train["CONTENT"], train["CLASS"])
    predictions = model.predict(test["CONTENT"])

    print(f"Training comments: {len(train)} | Test comments: {len(test)}")
    print(f"Mean 5-fold training accuracy: {scores.mean():.2%}")
    print(f"Held-out test accuracy: {accuracy_score(test['CLASS'], predictions):.2%}")
    print("Confusion matrix (rows: actual; columns: predicted; order: legitimate, spam)")
    print(confusion_matrix(test["CLASS"], predictions, labels=[0, 1]))


if __name__ == "__main__":
    main()
