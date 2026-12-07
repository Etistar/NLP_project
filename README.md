# YouTube spam filter — Eminem comments

This project trains a classifier that reads a comment under Eminem's **Love The Way You Lie** (ft. Rihanna) and decides whether it is legitimate or spam. The code is in `youtube_spam_classifier.py`. The written results are in `report.md`. The script follows the 12 steps in the assignment.

## How to run

From this folder:

```bash
pip install -r requirements.txt
python youtube_spam_classifier.py
```

The first run downloads three NLTK resources (`punkt`, `punkt_tab`, `stopwords`). Internet is required for that step only. Shuffling uses `random_state=42`, so the scores below come back the same every time you run the script.

## The data

File: `Youtube04-Eminem.csv` (UCI YouTube Spam Collection).

448 comments, 5 columns. The model uses only two of them:

| Column | Role |
| --- | --- |
| `CONTENT` | the comment text |
| `CLASS` | `0` = legitimate comment, `1` = spam |

`COMMENT_ID`, `AUTHOR`, and `DATE` identify the post. They are not words, so they are not bag-of-words features. `DATE` is also missing on 245 rows.

## What the script does, in order

### 1 and 2 — Load and explore

The CSV is loaded with pandas. Facts worth saying in the demo:

- 203 legitimate comments and 245 spam comments (54.7% spam).
- No missing text or labels. `DATE` is empty on 245 rows, and that column is not used.
- 36 texts are duplicates. They are kept.
- A legitimate comment is **41.6 characters** long on average. A spam comment is **170.9**.
- **31 of 245 spam comments** contain a link. **No** legitimate comment contains one.

### 3 — Clean the text with NLTK

Every comment goes through the preprocessing steps from the lab:

1. Decode HTML and remove tags such as `<br />`.
2. Replace links, including short domains with no `http`, by the token `url`.
3. Lowercase the text.
4. Split into words with `word_tokenize`.
5. Remove English stop words and punctuation.
6. Stem with `PorterStemmer`.

A real example from the file:

- before: `+447935454150 lovely girl talk to me xxx`
- after: `love girl talk xxx`

Eight comments stay empty after cleaning (emoji, a year, or a smiley). They become a row of zeros.

### 4 — Bag of words (`CountVectorizer`)

`count_vectorizer.fit_transform()` turns the cleaned texts into word counts.

- shape: **448 comments × 1,192 words**
- 99.22% of the cells are zero

### 5 — TF-IDF

`TfidfTransformer` rescales that table. **The shape stays 448 × 1,192.** On the example above, `love` drops to 0.28 and `xxx` stays at 0.62, because `xxx` is rare.

### 6 and 7 — Shuffle, then split, with pandas

`sample(frac=1)` shuffles the rows with the label attached. The split does not use `train_test_split`:

- training: **336 rows** (75%), 155 legitimate and 181 spam
- test: **112 rows** (25%), 48 legitimate and 64 spam

### 8 — Naive Bayes

The classifier is `MultinomialNB`, the Naive Bayes variant used for word counts and TF-IDF. `GaussianNB` from the numeric lab is for continuous measurements, not for a vocabulary.

### 9 — Cross-validation on the training set only

5 folds: 89.71%, 86.57%, 94.03%, 86.57%, 80.60%.

**Mean: 87.49%.**

### 10 — Test

|  | predicted legitimate (0) | predicted spam (1) |
| --- | ---: | ---: |
| actual legitimate (0) | 39 | 9 |
| actual spam (1) | 3 | 61 |

**Test accuracy: 89.29%.** The model catches 61 spam comments, misses 3, and blocks 9 real comments.

Spam words: `check`, `youtub`, `subscrib`, `channel`, `url`, `pleas`, `new`, `playlist`, `call`, `video`.

Legitimate words: `fox`, `megan`, `charli`, `lost`, `best`, `billion`, `ever`, `bad`, `fuck`, `love`. The first four are rare words from a few fan comments. `best`, `billion`, `ever`, and `love` are the general fan language.

### 11 — Six new comments

4 legitimate, 2 spam. Result: **5/6**.

| Expected | Predicted | Spam probability | Comment |
| --- | --- | ---: | --- |
| legitimate | legitimate | 18.3% | Eminem and Rihanna sound perfect together. I love this song. |
| legitimate | legitimate | 4.8% | Love The Way You Lie is still one of the best songs ever. |
| legitimate | legitimate | 42.0% | Watching this in 2026 and the song never gets old. |
| legitimate | spam | 74.7% | The story in this video is powerful and the beat is incredible. |
| spam | spam | 98.1% | Check out my rapping video and subscribe to my channel http://bit.ly/free-views-now |
| spam | spam | 96.2% | Help me get subscribers, visit www.fastcash-prize.biz and follow my channel. |

The fourth sentence is a real reaction, but `video` is a spam word in this file, so the bag-of-words model flags it. Full discussion is in `report.md`.

### 11B — Additional comment testing

Six additional comments (4 legitimate and 2 spam) were tested
using the existing trained classifier.

| Expected | Predicted | Spam probability | Comment |
| --- | --- | ---: | --- |
| legitimate | legitimate | 46.0% | Eminem's lyrics are still meaningful after all these years. |
| legitimate | legitimate | 44.9% | Rihanna's voice makes this song unforgettable. |
| legitimate | legitimate | 49.9% | This video deserves millions of views. |
| legitimate | spam | 73.2% | I subscribed to Eminem's official channel years ago. |
| spam | spam | 89.6% | Subscribe to my channel and get 1,000 free followers! |
| spam | spam | 80.5% | Earn money from home. Visit my profile for details! |

**Additional testing accuracy: 5/6 (83.33%).**

**Combined comment testing: 10/12 (83.33%).**

The fourth comment was incorrectly classified as spam, likely
because it contains words such as subscribe and channel.
The third comment was correctly classified, but its spam
probability was very close to 50%.

These results show that the bag-of-words model has difficulty
understanding the context of certain words. The original
model training and held-out test accuracy remain unchanged.
## Data visualization

Four charts are generated using Matplotlib to help explain the dataset and model performance:

- **Comment distribution:** Compares 203 legitimate and 245 spam comments.
- **Average comment length:** Shows that spam comments are approximately four times longer than legitimate comments.
- **Cross-validation accuracy:** Displays the accuracy of each fold and the mean accuracy of 87.49%.
- **Confusion matrix:** Visualizes correct and incorrect predictions on the test dataset.

The visualizations use the existing calculated results without changing the preprocessing, model training, or prediction accuracy.

## Statistical analysis (`statistical_analysis.py`)

A separate module. It reuses the main script's NLTK cleaning, seed 42 and 75 / 25 pandas split, and does not change any result of the main script (it re-checks them: 87.49% CV, 89.29% test).

```bash
python statistical_analysis.py
```

| Question | Raw counts | TF-IDF |
| --- | ---: | ---: |
| 5-fold CV mean ± std (seed 42) | 87.79% ± 3.58 | 87.49% ± 4.92 |
| 95% t-interval of the CV mean | 83.3 – 92.2% | 81.4 – 93.6% |
| Test accuracy (seed 42) | 91.07% | 89.29% |
| Recall: legitimate / spam | 0.94 / 0.89 | 0.81 / 0.95 |
| Test accuracy over 30 shuffles: mean (min – max) | 88.36% (79.5 – 94.6) | 86.49% (80.4 – 92.9) |

- **Feature scaling.** On this file raw counts score higher than TF-IDF. TF-IDF was better in only 4 of 30 shuffles (paired t-test p < 0.0001; indicative, as the shuffles reuse the same 448 comments). TF-IDF also shifts the errors: it catches more spam but blocks more real comments. A likely reason is that Multinomial Naive Bayes is built for counts, and TF-IDF normalization shrinks every word inside the long spam comments.
- **Variance.** One 112-comment test set moves by about 0.9 points per comment, and TF-IDF test accuracy ranges from 80.4% to 92.9% across shuffles, so differences of 1–2 points between single runs are noise.
- **Feature weights.** 8 of the top 10 spam words are the same with either representation (check, url, youtub, subscrib, channel, call, pleas, new). TF-IDF adds playlist and video; raw counts add start and work.

Charts: `figures/scaling_effect.png`, `figures/stability_over_shuffles.png`. Full output: `figures/statistical_analysis_output.txt`.

## What to say in the conclusion

Spam here is self-promotion: check, subscribe, channel, playlist, link. Real comments talk about the song and the artists. Test accuracy is 89.29%, close to the 87.49% cross-validation mean. The model still blocks some real comments, and it cannot tell “the story in this video” from “check out this video” once both are reduced to the stem `video`.

The additional testing produced 5 correct predictions out of
6, bringing the combined result to 10 out of 12 (83.33%).
These examples further demonstrate the limitations of
word-based classification.

## For the 10-minute presentation

1. Show the CSV and explain `CONTENT` / `CLASS` (1 min).
2. Give the exploration numbers: 448 rows, 203 / 245, length 42 versus 171, links only in spam, 245 missing dates that are not used (1 min).
3. Show the phone-number comment before and after NLTK (1 min).
4. Explain the shape 448 × 1,192, then say that TF-IDF keeps that shape and changes the weights (2 min).
5. State the pandas split 336 / 112, the 5-fold mean 87.49%, and read the matrix (2 min).
6. Run section 11. Both spam lines are obvious. Spend time on the sentence with `video`, which is the one mistake (2 min).
7. Close with the two word lists (1 min).

## If someone asks about the order of the steps

The assignment numbers bag of words and TF-IDF before the split, so the vocabulary and the IDF weights also see the test texts. The test labels are used only at the end, for the matrix. This code follows that order.

## Files

| File | Role |
| --- | --- |
| `youtube_spam_classifier.py` | the full pipeline, one section per requirement |
| `Youtube04-Eminem.csv` | the group's data |
| `report.md` | the same report, in Markdown |
| `Report - YouTube Spam Classifier.docx` | the report to hand in, in Word |
| `Slides - YouTube Spam Classifier.pptx` | the 17 slides for the demo |
| `statistical_analysis.py` | raw counts vs TF-IDF, variance, precision / recall / F1, feature weights |
| `figures/` | charts and output of `statistical_analysis.py` |
| `requirements.txt` | pandas, numpy, nltk, scikit-learn, scipy, matplotlib |
| `README.md` | this explanation |