"""Count exact comment texts shared by the training and test sets."""

import pandas as pd

from youtube_spam_classifier import DATA_PATH, RANDOM_STATE


def main():
    comments = pd.read_csv(DATA_PATH, usecols=["CONTENT", "CLASS"])
    comments = comments.sample(frac=1, random_state=RANDOM_STATE)
    split_at = int(len(comments) * 0.75)
    train = comments.iloc[:split_at]
    test = comments.iloc[split_at:]

    # Count each test row once, even if its text occurs many times in training.
    shared = test.loc[test["CONTENT"].isin(train["CONTENT"])]
    class_counts = shared["CLASS"].value_counts()

    print(f"Test rows with text also in training: {len(shared)}/{len(test)}")
    print(f"Distinct shared texts: {shared['CONTENT'].nunique()}")
    print(f"Matching legitimate rows: {class_counts.get(0, 0)}")
    print(f"Matching spam rows: {class_counts.get(1, 0)}")


if __name__ == "__main__":
    main()
