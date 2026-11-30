# YouTube spam filter — Shakira comments

This project trains a classifier that reads a comment under Shakira's **Waka Waka** video and decides whether it is legitimate or spam. The code is in `youtube_spam_classifier.py`. It follows the 12 steps in the assignment.

## How to run

From this folder:

```bash
pip install -r requirements.txt
python youtube_spam_classifier.py
```

The first run downloads three NLTK resources (`punkt`, `punkt_tab`, `stopwords`). Internet is required for that step only. Shuffling uses `random_state=42`, so the scores below come back the same every time you run the script.

## The data

File: `Youtube05-Shakira.csv` (UCI YouTube Spam Collection).

370 comments, 5 columns. The model uses only two of them:

| Column | Role |
| --- | --- |
| `CONTENT` | the comment text |
| `CLASS` | `0` = legitimate comment, `1` = spam |

`COMMENT_ID`, `AUTHOR`, and `DATE` identify the post. They are not words, so they are not bag-of-words features.

## What the script does, in order

### 1 and 2 — Load and explore

The CSV is loaded with pandas. Facts worth saying in the demo:

- 196 legitimate comments and 174 spam comments (47% spam). The file is almost balanced.
- No missing values.
- 39 texts are duplicates. They are kept: the assignment asks for exploration, and it does not ask to drop rows.
- A legitimate comment is **31 characters** long on average. A spam comment is **196**. Spam comments are long ads. Real comments are short ("Nice song", "I love this song").
- **28 of 174 spam comments** contain a link (`http`, `www`, or a short domain such as `adf.ly`). **No** legitimate comment contains one.

### 3 — Clean the text with NLTK

Every comment goes through the preprocessing steps from the lab:

1. Decode HTML (`&#39;` becomes `'`, and tags such as `<br />` are removed).
2. Replace links with the single token `url`. This includes links with no `http`, for example `adf.ly /KlD3Y`. Without that step, those three spam comments became an empty row and the model could no longer see the link.
3. Lowercase the text.
4. Split into words with `word_tokenize`.
5. Remove English stop words (`the`, `a`, `and`, ...) and punctuation.
6. Stem with `PorterStemmer`: `subscriber` and `subscribing` both become `subscrib`.

A real example from the file:

- before: `SEE SOME MORE SONG OPEN GOOGLE AND TYPE Shakira GuruOfMovie`
- after: `see song open googl type shakira guruofmovi`

Three comments stay empty after cleaning: `:)` twice, and `Your the best` followed by emojis. No English word is left. They become a row of zeros.

### 4 — Bag of words (`CountVectorizer`)

`count_vectorizer.fit_transform()` turns the cleaned texts into a table of word counts.

- shape: **370 comments × 973 words**
- 99.15% of the cells are 0 (each comment uses only a few words from the vocabulary)

For the spam example above, the count is 1 for `see`, `song`, `open`, `googl`, `type`, `shakira`, and `guruofmovi`.

### 5 — TF-IDF

`TfidfTransformer` rescales that table. **The shape stays 370 × 973.** TF-IDF does not drop columns. It lowers the weight of words that appear in many comments (`song`, `shakira`) and leaves a higher weight on rare words (`guruofmovi`).

On the same example, `song` goes from 1 to 0.19, and `guruofmovi` rises to 0.48.

### 6 and 7 — Shuffle, then split, with pandas

The TF-IDF table is put back into a DataFrame, with `CLASS` kept on the same row as its words. `sample(frac=1)` shuffles every row. The label stays attached to its features.

The split does **not** use `train_test_split`, as the assignment requires:

- training: **277 rows** (75%), 148 legitimate and 129 spam
- test: **93 rows** (25%), 48 legitimate and 45 spam

The class column is then separated from the 973 word columns.

### 8 — Naive Bayes

The classifier is `MultinomialNB`. This is the Naive Bayes variant built for word counts and TF-IDF weights, the one used for spam filtering. `GaussianNB` from the numeric lab is for continuous measurements (the file `data_multivar_nb.txt`), not for a vocabulary.

### 9 — Cross-validation on the training set only

5 folds. Accuracy of each fold: 94.64%, 89.29%, 85.45%, 89.09%, 87.27%.

**Mean: 89.15%.**

### 10 — Test

Confusion matrix on the 93 comments that were not used for `fit`:

|  | predicted legitimate (0) | predicted spam (1) |
| --- | ---: | ---: |
| actual legitimate (0) | 48 | 0 |
| actual spam (1) | 6 | 39 |

**Test accuracy: 93.55%.**

Reading the matrix: all 48 real comments in the test set are kept. 39 of 45 spam comments are blocked. 6 spam comments get through.

Words that push a comment toward spam: `subscrib`, `check`, `pleas`, `channel`, `url`, `thank`, `money`, `video`, `youtub`, `cover`.

Words that push a comment toward legitimate: `shakira`, `love`, `perfect`, `best`, `wow`, `waka`, `beauti`, `rememb`, `song`, `cup`.

### 11 — Six new comments

4 legitimate, 2 spam. They go through the same cleaning, then through `transform` (the vocabulary already learned). Result: **6/6**.

| Expected | Spam probability | Comment |
| --- | ---: | --- |
| legitimate | 7.4% | Waka Waka still gives me chills, best World Cup song ever. |
| legitimate | 26.2% | Shakira's voice is so unique, I replay this video every week. |
| legitimate | 42.9% | Watching this in 2026 with my kids and the song never gets old. |
| legitimate | 35.7% | The dance in this video is incredible. Love the energy. |
| spam | 93.9% | Check out my channel and subscribe for a free iPhone http://bit.ly/free-iphone-now |
| spam | 82.8% | Earn cash from home, click www.fastcash-prize.biz and follow my channel. |

The two legitimate sentences that contain "video" rise to 26–36%. In this file, `video` is a spam word, because people write "check my video". The final decision stays "legitimate" because of `shakira` and `love`.

## What to say in the conclusion

Bag of words, TF-IDF, and Naive Bayes separate the two kinds of text on this video. A fan talks about Shakira, Waka Waka, and the song. A spam comment talks about subscribing, a channel, money, or posts a link. On the test set the model reaches 93.55% accuracy and does not block any real comment. It lets 6 of 45 spam comments through: those messages look less like the usual ads.

The cross-validation mean (89.15%) is the more stable number. Test accuracy is a bit higher because the test set has only 93 rows.

## For the 10-minute presentation

1. Show the CSV and explain `CONTENT` / `CLASS` (1 min).
2. Give the exploration numbers: 370 rows, 196 / 174, length 31 versus 196, links only in spam (1 min).
3. Show one comment before and after NLTK (1 min).
4. Explain the shape 370 × 973, then say that TF-IDF keeps that shape and changes the weights (2 min).
5. State the pandas split 277 / 93, the 5-fold mean 89.15%, and read the matrix (2 min).
6. Run section 11 and comment on the 6 sentences, especially the word `video` (2 min).
7. Close with the two word lists (1 min).

The script already prints the sections in this order. Run it and scroll through the output.

## If someone asks about the order of the steps

The assignment numbers bag of words and TF-IDF **before** the split. The vocabulary and the IDF weights therefore also see the test texts. The test labels are used only at the end, for the matrix. A stricter pipeline would fit `CountVectorizer` and `TfidfTransformer` on the 277 training texts only. This code follows the order the assignment asks for.

## Files

| File | Role |
| --- | --- |
| `youtube_spam_classifier.py` | the full pipeline, commented, one section per requirement |
| `Youtube05-Shakira.csv` | the group's data |
| `requirements.txt` | pandas, numpy, nltk, scikit-learn |
| `Project assignment (NLP).epub` | the assignment |
| `README.md` | this explanation |
