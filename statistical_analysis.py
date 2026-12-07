# -*- coding: utf-8 -*-
"""
Statistical analysis of the YouTube spam classifier (Eminem file).

Author: Elshan Aliyev

This module does not change the main pipeline in youtube_spam_classifier.py.
It reuses that script's NLTK preprocessing and its exact shuffle and 75/25
split, then asks four questions the main script does not answer:

1. Feature scaling: does TF-IDF actually help compared with raw word counts?
2. Variance: how much do the scores move between cross-validation folds,
   and between different random shuffles of the data?
3. Error types: precision, recall and F1 for each class, not only accuracy.
4. Feature weights: which words the model relies on, and how that list
   shifts when the counts are rescaled with TF-IDF.

Run:  python statistical_analysis.py
Charts are saved to the figures/ folder.
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB

import youtube_spam_classifier as pipeline   # the team's script: preprocess(), paths, seed

RANDOM_STATE = pipeline.RANDOM_STATE          # 42, the same seed as the main script
N_SEEDS = 30                                  # extra shuffles for the stability test
FIGURE_DIR = os.path.join(pipeline.BASE_DIR, "figures")


class SpamStatsAnalyzer:
    """Builds both feature representations and runs the statistical checks."""

    def __init__(self, data_path=pipeline.DATA_PATH, random_state=RANDOM_STATE):
        self.random_state = random_state
        self._prepare_nltk()
        self.df = pd.read_csv(data_path, encoding="utf-8")
        # Same cleaning function as the main script, so the vocabulary matches.
        self.df["CLEAN_CONTENT"] = self.df["CONTENT"].apply(pipeline.preprocess)
        self.y = self.df["CLASS"].to_numpy()

        # Bag of words (raw counts) and TF-IDF, fitted exactly as in the main script.
        self.count_vectorizer = CountVectorizer()
        self.X_counts = self.count_vectorizer.fit_transform(self.df["CLEAN_CONTENT"])
        self.X_tfidf = TfidfTransformer().fit_transform(self.X_counts)
        self.feature_names = self.count_vectorizer.get_feature_names_out()
        self.representations = {"Raw counts": self.X_counts, "TF-IDF": self.X_tfidf}

    @staticmethod
    def _prepare_nltk():
        """The main script fills its stop-word list and stemmer inside main();
        set them here so pipeline.preprocess() can be called directly."""
        pipeline.ensure_nltk_data()
        pipeline.STOP_WORDS = set(stopwords.words("english"))
        pipeline.STEMMER = PorterStemmer()

    # ------------------------------------------------------------------ split
    def split_indices(self, seed):
        """Row indices for the pandas shuffle (sample(frac=1)) and the 75/25 cut,
        the same procedure as steps 6-7 of the main script."""
        order = pd.Series(np.arange(len(self.df))).sample(frac=1, random_state=seed).to_numpy()
        cut = int(len(order) * 0.75)
        return order[:cut], order[cut:]

    # --------------------------------------------------------------- evaluate
    def evaluate(self, X, seed):
        """Fit MultinomialNB on the training rows; return CV folds and test metrics."""
        train_idx, test_idx = self.split_indices(seed)
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = self.y[train_idx], self.y[test_idx]

        model = MultinomialNB().fit(X_train, y_train)
        folds = cross_val_score(MultinomialNB(), X_train, y_train, cv=5, scoring="accuracy")
        y_pred = model.predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=[0, 1], zero_division=0)
        return {
            "model": model,
            "folds": folds,
            "test_accuracy": accuracy_score(y_test, y_pred),
            "precision": precision, "recall": recall, "f1": f1,
        }

    @staticmethod
    def confidence_interval(values, level=0.95):
        """Two-sided t-interval for the mean (5 folds is a small sample, so t, not z)."""
        values = np.asarray(values)
        half = stats.t.ppf((1 + level) / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
        return values.mean() - half, values.mean() + half

    # ---------------------------------------------------------------- reports
    def scaling_and_variance_report(self):
        """Q1-Q3 on the team's split (seed 42)."""
        print_header("1-3. Raw counts vs TF-IDF on the team's split (seed {})".format(self.random_state))
        results = {}
        for name, X in self.representations.items():
            r = self.evaluate(X, self.random_state)
            results[name] = r
            low, high = self.confidence_interval(r["folds"])
            print("\n{}".format(name))
            print("  CV folds          :", np.round(r["folds"] * 100, 2))
            print("  CV mean +/- std   : {:.2f}% +/- {:.2f} points".format(
                r["folds"].mean() * 100, r["folds"].std(ddof=1) * 100))
            print("  95% t-interval    : {:.2f}% to {:.2f}%".format(low * 100, high * 100))
            print("  Test accuracy     : {:.2f}%".format(r["test_accuracy"] * 100))
            for label, cls in [("legitimate (0)", 0), ("spam (1)", 1)]:
                print("  {:<15} precision {:.2f}  recall {:.2f}  F1 {:.2f}".format(
                    label, r["precision"][cls], r["recall"][cls], r["f1"][cls]))
        return results

    def stability_report(self):
        """Q2b: repeat the shuffle with N_SEEDS different seeds. The spread of test
        accuracy shows how much a single 112-comment test set can vary by chance."""
        print_header("2b. Stability over {} different shuffles".format(N_SEEDS))
        scores = {name: [] for name in self.representations}
        for seed in range(N_SEEDS):
            for name, X in self.representations.items():
                scores[name].append(self.evaluate(X, seed)["test_accuracy"])
        for name, values in scores.items():
            values = np.array(values)
            print("{:<11} test accuracy mean {:.2f}%  std {:.2f}  min {:.2f}%  max {:.2f}%".format(
                name, values.mean() * 100, values.std(ddof=1) * 100, values.min() * 100, values.max() * 100))
        diff = np.array(scores["TF-IDF"]) - np.array(scores["Raw counts"])
        t_stat, p_value = stats.ttest_rel(scores["TF-IDF"], scores["Raw counts"])
        print("TF-IDF minus raw counts: mean {:+.2f} points; TF-IDF better in {} of {} shuffles".format(
            diff.mean() * 100, int((diff > 0).sum()), N_SEEDS))
        print("Paired t-test: t = {:.2f}, p {}".format(
            t_stat, "< 0.0001" if p_value < 0.0001 else "= {:.4f}".format(p_value)))
        print("(Note: the 30 shuffles reuse the same 448 comments, so they are not fully "
              "independent; treat the p-value as indicative.)")
        return scores

    def weight_shift_report(self, results, top_n=10):
        """Q4: rank words by how strongly they push toward spam, for both representations."""
        print_header("4. Feature weights: top {} spam words, counts vs TF-IDF".format(top_n))
        tables = {}
        for name, r in results.items():
            log_prob = r["model"].feature_log_prob_
            strength = log_prob[1] - log_prob[0]          # log P(word|spam) - log P(word|legit)
            order = np.argsort(strength)[::-1]
            tables[name] = [self.feature_names[i] for i in order[:top_n]]
        counts_top, tfidf_top = tables["Raw counts"], tables["TF-IDF"]
        print("{:<5}{:<16}{:<16}".format("Rank", "Raw counts", "TF-IDF"))
        for i in range(top_n):
            print("{:<5}{:<16}{:<16}".format(i + 1, counts_top[i], tfidf_top[i]))
        shared = sorted(set(counts_top) & set(tfidf_top))
        print("Words in both top-{} lists ({}): {}".format(top_n, len(shared), shared))
        print("Only with raw counts:", [w for w in counts_top if w not in tfidf_top])
        print("Only with TF-IDF   :", [w for w in tfidf_top if w not in counts_top])
        return tables

    # ----------------------------------------------------------------- charts
    def save_charts(self, results, scores):
        os.makedirs(FIGURE_DIR, exist_ok=True)
        names = list(results)

        # Chart 1: CV mean with t-interval error bars, plus test accuracy
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = np.arange(len(names))
        means = [results[n]["folds"].mean() * 100 for n in names]
        errors = [(results[n]["folds"].mean() - self.confidence_interval(results[n]["folds"])[0]) * 100 for n in names]
        tests = [results[n]["test_accuracy"] * 100 for n in names]
        ax.bar(x - 0.18, means, 0.36, yerr=errors, capsize=6, label="5-fold CV mean (95% interval)", color="steelblue")
        ax.bar(x + 0.18, tests, 0.36, label="Test accuracy", color="orange")
        for xi, (m, t) in enumerate(zip(means, tests)):
            ax.text(xi - 0.18, 52, "{:.1f}%".format(m), ha="center", color="white", fontweight="bold")
            ax.text(xi + 0.18, 52, "{:.1f}%".format(t), ha="center", color="black", fontweight="bold")
        ax.set_xticks(x, names)
        ax.set_ylim(50, 100)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Effect of feature scaling: raw counts vs TF-IDF (seed 42)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURE_DIR, "scaling_effect.png"), dpi=150)
        plt.close(fig)

        # Chart 2: spread of test accuracy over 30 shuffles
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.boxplot([np.array(scores[n]) * 100 for n in names], tick_labels=names)
        for i, n in enumerate(names, start=1):
            ax.scatter(np.full(N_SEEDS, i) + np.random.default_rng(i).uniform(-0.08, 0.08, N_SEEDS),
                       np.array(scores[n]) * 100, alpha=0.5, s=14)
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title("Test accuracy over {} random shuffles".format(N_SEEDS))
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURE_DIR, "stability_over_shuffles.png"), dpi=150)
        plt.close(fig)
        print("\nCharts saved to:", FIGURE_DIR)


def print_header(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main():
    analyzer = SpamStatsAnalyzer()
    results = analyzer.scaling_and_variance_report()
    # Sanity check: the TF-IDF run must reproduce the main script's numbers.
    tfidf = results["TF-IDF"]
    print("\nSanity check vs main script: CV mean {:.2f}% (expected 87.49%), test {:.2f}% (expected 89.29%)".format(
        tfidf["folds"].mean() * 100, tfidf["test_accuracy"] * 100))
    scores = analyzer.stability_report()
    analyzer.weight_shift_report(results)
    analyzer.save_charts(results, scores)


if __name__ == "__main__":
    main()
