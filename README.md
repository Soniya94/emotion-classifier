# Emotion Classifier (TF-IDF + Logistic Regression)

A beginner NLP project that predicts the emotion of a short comment (joy, sadness, anger, fear, love or surprise). It includes a notebook with the full workflow and a small Streamlit dashboard for a live demo.

## Dataset

- **Name:** go_emotions (simplified version)
- **Source:** Hugging Face, `google-research-datasets/go_emotions`, made by Google Research
- **Licence:** Apache-2.0
- **Content:** English Reddit comments with emotion labels
- **Original split:** train 43,410, validation 5,426, test 5,427 comments

The dataset has 28 emotions and some comments have more than one label. To keep the project simple I:

1. kept only comments with exactly one label,
2. kept 6 clear emotions: joy, sadness, anger, fear, love, surprise,
3. applied the same rules to train, validation and test.

| Split | Comments after filtering |
|---|---|
| Train | 5,272 |
| Validation | 625 |
| Test | 638 |

In train, love has the most comments (1,427) and fear has the fewest (430), so the data is slightly imbalanced.

![Comments per emotion](outputs/emotion_counts.png)

## Method

1. **Clean the text** (`src/clean_text.py`): lowercase, convert curly apostrophes to straight ones, remove `[NAME]` placeholders and links, remove symbols and numbers, fix extra spaces.
2. **TF-IDF** (5,000 words): learned on the train set only, then applied to validation and test, to avoid data leakage.
3. **Logistic Regression** with `class_weight="balanced"` because the emotions are imbalanced.
4. **Evaluation** with macro F1 (every emotion counts equally), a per-emotion report and confusion matrices.

## Results

| Set | Accuracy | Macro F1 |
|---|---|---|
| Validation | 0.826 | 0.807 |
| Test (used once, at the end) | 0.817 | 0.806 |

Test results per emotion:

| Emotion | Precision | Recall | F1 |
|---|---|---|---|
| anger | 0.79 | 0.82 | 0.80 |
| fear | 0.83 | 0.80 | 0.81 |
| joy | 0.83 | 0.82 | 0.82 |
| love | 0.94 | 0.91 | 0.92 |
| sadness | 0.70 | 0.79 | 0.74 |
| surprise | 0.79 | 0.69 | 0.74 |

Love is predicted best. Sadness and surprise are the hardest on the test set. On validation, the most common mistake was surprise predicted as anger.

![Confusion matrix (validation)](outputs/confusion_matrix.png)
![Confusion matrix (test)](outputs/confusion_matrix_test.png)

## Live demo (Streamlit dashboard)

The dashboard loads the saved model from the `models` folder. You type a sentence, and it shows the predicted emotion, the confidence and a bar chart with the probability of all 6 emotions.

```
streamlit run app.py
```

Then open `http://localhost:8501` in the browser (it usually opens automatically).

## How to run

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

- **Notebook:** open `notebooks/emotion_classifier.ipynb`, select the `venv` kernel and click **Run All**. The dataset is downloaded automatically from Hugging Face.
- **Dashboard:** run `streamlit run app.py` from the main folder.

## Limitations

- TF-IDF counts words but ignores word order and context, so sarcasm and similar-sounding emotions get mixed up. For example, "I feel nervous" is predicted as sadness instead of fear.
- Cleaning removes punctuation such as "!", which can carry emotion.
- Validation and test sets are small (625 and 638 comments), so scores for small classes can change a little.
- Only 6 of the 28 emotions are used, and only single-label comments.

## Possible improvements

- Keep punctuation or add word pairs (bigrams).
- Try a transformer model.
- Use more emotions and multi-label prediction.

## Project structure

```
emotion-classifier/
├── app.py             (Streamlit dashboard)
├── notebooks/emotion_classifier.ipynb
├── src/clean_text.py
├── models/            (model.joblib, vectorizer.joblib)
├── outputs/           (graphs)
├── data/
├── requirements.txt
└── README.md
```

## Credits

- Dataset: go_emotions, Google Research (Apache-2.0), via Hugging Face.

Author: Soniya Pariyar