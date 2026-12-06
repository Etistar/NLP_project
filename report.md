# Report: YouTube spam comment classifier

**Dataset:** UCI YouTube Spam Collection, `Youtube04-Eminem.csv`  
**Video:** Eminem — Love The Way You Lie (ft. Rihanna)  
**Model:** bag of words, TF-IDF, Multinomial Naive Bayes  
**Code:** `youtube_spam_classifier.py`

## 1. Purpose

YouTube comments under a popular video mix real reactions with spam: channel promotions, fake view offers, and copied “check out this video” lines. This project trains a text classifier that reads one comment and labels it legitimate (`CLASS = 0`) or spam (`CLASS = 1`).

The pipeline follows the assignment: explore the file, clean the text with NLTK, build a bag of words, rescale it with TF-IDF, shuffle and split with pandas, fit Naive Bayes, check it with 5-fold cross-validation, then test it and try six new comments.

## 2. Data

The file has **448 comments** and 5 columns.

| Column | Used by the model | Why |
| --- | --- | --- |
| `CONTENT` | yes | the comment text, the only linguistic feature |
| `CLASS` | yes, as the label | `0` legitimate, `1` spam |
| `COMMENT_ID` | no | an identifier, not a word |
| `AUTHOR` | no | a name, not part of the bag of words |
| `DATE` | no | a timestamp; also missing on 245 rows |

There are no missing values in `CONTENT` or `CLASS`. `DATE` is empty for 245 comments, many of them spam. The model never reads that column, so those gaps do not affect training.

## 3. Exploration

| Fact | Value |
| --- | --- |
| Legitimate comments (`0`) | 203 (45.3%) |
| Spam comments (`1`) | 245 (54.7%) |
| Duplicate `CONTENT` | 36 |
| Duplicate `COMMENT_ID` | 2 |
| Mean length, legitimate | 41.6 characters |
| Mean length, spam | 170.9 characters |
| Comments with a link | 0 legitimate, 31 spam |

The two classes are close in size, with slightly more spam. Spam comments are about four times longer because they are advertisements. Real comments are short reactions such as “Cool” or “I always end up coming back to this song”. Links appear only in spam. Duplicate texts were kept, because the assignment asks for exploration and does not ask to drop rows.

A typical spam comment from the top of the file is a phone number plus “lovely girl talk to me xxx”. A typical legitimate comment is “I always end up coming back to this song”.

## 4. Preprocessing

Each comment is prepared with NLTK before any counting:

1. HTML is decoded (`&#39;` becomes `'`, tags such as `<br />` are removed).
2. Links, including short domains such as `adf.ly` with no `http`, are replaced by the single token `url`.
3. The text is lowercased.
4. `word_tokenize` splits it into words.
5. English stop words and punctuation are removed.
6. `PorterStemmer` reduces each word to a stem (`subscriber` becomes `subscrib`).

Example from the file:

- before: `+447935454150 lovely girl talk to me xxx`
- after: `love girl talk xxx`

The phone number disappears because it is not a word. `lovely` stems to `love`, and `me` is a stop word.

Eight comments are empty after cleaning. They contain only emoji, a year, or a smiley (`:)`, `:D`, `2010:(`). They become a row of zeros.

## 5. Features

### Bag of words

`CountVectorizer.fit_transform()` turns the cleaned comments into word counts.

- Shape: **448 comments × 1,192 words**
- 4,174 cells are non-zero
- **99.22%** of the matrix is zero, which is normal: one comment uses only a few words from the vocabulary

For the phone-number spam comment, the counts are 1 for `love`, `girl`, `talk`, and `xxx`.

### TF-IDF

`TfidfTransformer` rescales those counts. **The shape stays 448 × 1,192.** TF-IDF does not remove columns. It lowers words that show up in many comments and keeps a higher weight on words that show up in few comments.

On the same comment, `love` falls to 0.28 because it is common, while `xxx` stays at 0.62 because it is rare and distinctive.

## 6. Shuffle and split

The TF-IDF matrix is placed in a pandas DataFrame with `CLASS` on the same row. `sample(frac=1, random_state=42)` shuffles every row, so the label stays attached to its words. The seed makes the demo repeatable.

The split uses pandas index slicing, not `train_test_split`:

| Set | Rows | Share | Legitimate | Spam |
| --- | ---: | ---: | ---: | ---: |
| Training | 336 | 75% | 155 | 181 |
| Test | 112 | 25% | 48 | 64 |

The class column is then separated from the 1,192 word columns.

## 7. Model

The classifier is `MultinomialNB`. This is the Naive Bayes variant made for word counts and TF-IDF weights, which is the usual model for a spam filter. `GaussianNB` from the numeric lab is for continuous measurements, not for a vocabulary.

The model is fit on the training set only. 5-fold cross-validation is also run on the training set only. The test set is used once, at the end.

## 8. Results

### Cross-validation

Accuracy on the five training folds: 89.71%, 86.57%, 94.03%, 86.57%, 80.60%.

**Mean accuracy: 87.49%.**

### Test set

|  | Predicted legitimate | Predicted spam |
| --- | ---: | ---: |
| Actual legitimate | 39 | 9 |
| Actual spam | 3 | 61 |

**Test accuracy: 89.29%** (100 of 112 comments).

- 39 real comments were kept
- 9 real comments were blocked by mistake
- 61 spam comments were caught
- 3 spam comments were missed

The test score (89.29%) sits close to the cross-validation mean (87.49%), so the result is stable on this file.

### Words the model relies on

Strongest spam words: `check`, `youtub`, `subscrib`, `channel`, `url`, `pleas`, `new`, `playlist`, `call`, `video`.

Strongest legitimate words: `fox`, `megan`, `charli`, `lost`, `best`, `billion`, `ever`, `bad`, `fuck`, `love`.

The spam list is the pattern in the file: “check out this video on YouTube”, “subscribe to my channel”, “please”, and a link. The legitimate list is less general. `best`, `ever`, `billion`, and `love` are real fan language (“almost a billion views”, “one of the best songs”). `fox`, `megan`, `charli`, and `lost` are rare words from a few specific comments (Megan Fox, Charlie from the show Lost). TF-IDF gives rare words a high weight, so a handful of fan comments can push those stems toward the legitimate class.

## 9. Six new comments

The assignment asks for four legitimate comments and two spam comments, passed through the same cleaning and through `transform` (the vocabulary already learned, not a new one).

| Expected | Predicted | Spam probability | Comment |
| --- | --- | ---: | --- |
| legitimate | legitimate | 18.3% | Eminem and Rihanna sound perfect together. I love this song. |
| legitimate | legitimate | 4.8% | Love The Way You Lie is still one of the best songs ever. |
| legitimate | legitimate | 42.0% | Watching this in 2026 and the song never gets old. |
| legitimate | **spam** | 74.7% | The story in this video is powerful and the beat is incredible. |
| spam | spam | 98.1% | Check out my rapping video and subscribe to my channel http://bit.ly/free-views-now |
| spam | spam | 96.2% | Help me get subscribers, visit www.fastcash-prize.biz and follow my channel. |

**5 out of 6 are correct.** Both spam comments are caught with a probability above 96%, because they contain `check`, `subscrib`, `channel`, and `url`.

The missed legitimate comment is classified spam because, after cleaning, it is mostly `stori video power beat incred`. `video` is one of the strongest spam words in this file. The sentence is a real reaction, but it uses the same word promoters use in “check out this video”. That is a limit of a bag of words: word order and intent are ignored, so one shared word can flip the label.

## 10. Conclusion

On the Eminem comments, bag of words plus TF-IDF plus Multinomial Naive Bayes separates most spam from most real reactions. Spam in this file is self-promotion and solicitation. Real comments talk about the song, the view count, and the artists. The test accuracy is **89.29%**, in line with the **87.49%** cross-validation mean.

The model is cautious about links and subscription language, and it still makes two kinds of mistakes. It blocks 9 legitimate comments in the test set, and it flags a new fan sentence that happens to contain the word “video”. A bag-of-words model cannot tell “the story in this video” from “check out this video” once both have been reduced to the stem `video`.

## 11. Note on the order of the steps

The assignment builds the bag of words and the TF-IDF weights before the split. The vocabulary and the IDF statistics therefore also see the test texts. The test labels are used only to score the confusion matrix. A stricter pipeline would fit `CountVectorizer` and `TfidfTransformer` on the 336 training comments only. This project follows the order written in the assignment.

## Optional validation check

Run `python validation_check.py` to repeat the evaluation with the same
336 training and 112 test comments. The pipeline fits the vocabulary and TF-IDF
weights inside each training fold. For the final test, it learns those
features from all 336 training comments before predicting the 112 test labels.

| Evaluation | Mean 5-fold accuracy | Test accuracy |
| --- | ---: | ---: |
| Feature fitting on all comments | 87.49% | 89.29% |
| Feature fitting inside each training split | 86.89% | 87.50% |

With training-only feature fitting, the test predictions included 36 legitimate
comments kept, 12 incorrectly flagged, 2 spam comments missed, and 62 caught.
Both runs retain duplicate comments, so repeated text can still appear across
splits.
