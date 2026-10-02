# AI Fake News Detector

A machine-learning model that classifies news articles as **real or fake** using NLP (TF-IDF + linear models), with a focus on **finding and removing data leakage** so the reported accuracy reflects real learning.

## Results

| Model (cleaned text) | CV Accuracy | CV F1 (fake) |
|---|---|---|
| **Linear SVM** | **98.58%** | **0.984 ± 0.001** |
| Logistic Regression | 97.35% | 0.970 |
| Naive Bayes | 94.42% | 0.938 |

**Final held-out test set (Linear SVM, 7,732 articles):** 98.60% accuracy · 98.99% precision · 97.91% recall · 108 errors

![Confusion matrix](results/confusion_matrix.png)

## Key finding: data leakage

A first model scored 98.5%, but its top "real news" words were `reuters`, `washington reuters`, and weekday names, and its top "fake news" words included `featured image` and `getty images`.

- **99.2%** of real articles contained a `(Reuters)` dateline vs **0%** of fake articles
- **49.7%** of fake articles contained photo credits ("Featured image via…") vs **0%** of real ones

The model was learning **who published** the article instead of **what it said**. I wrote a regex cleaning step that removes datelines, source names, photo credits, URLs, and Twitter handles, then re-evaluated everything on the cleaned text.

| Experiment (Logistic Regression) | Accuracy | F1 (fake) |
|---|---|---|
| Raw text (with shortcuts) | 98.53% | 0.984 |
| Cleaned text | 97.41% | 0.971 |
| Headline only (stress test) | 93.87% | 0.930 |

## Error analysis
- **False positives (35):** real *feature stories* with an emotional, narrative tone were flagged as fake.
- **False negatives (73):** fake articles written in a neutral, news-like tone were missed.
- **Takeaway:** the model learns writing style, not factual accuracy. Calm, professional-sounding misinformation is its main blind spot.

## Limitations
- All real articles come from one outlet (Reuters), so the model may not generalize to other real news sources.
- Articles are from 2015–2018 and are mostly about U.S. politics.
- It classifies style, not truth. It's meant to flag articles for human fact-checkers, not replace them.

## Pipeline
1. Load and label data (44,898 articles) → remove 5,793 duplicates and 631 empty articles
2. Detect and remove source leakage (regex cleaning)
3. TF-IDF features (unigrams + bigrams, English stop words removed)
4. Stratified 80/20 train/test split, `random_state=42` for reproducibility
5. 5-fold cross-validation to compare Logistic Regression, Naive Bayes, Linear SVM
6. Final evaluation on held-out test set + confusion matrix + error analysis

## How to run
```bash
git clone https://github.com/YOUR-USERNAME/ai-fake-news-detector.git
cd ai-fake-news-detector
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Download `Fake.csv` and `True.csv` from the [Kaggle Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset), put them in `data/`, then run `fake_news_detector.ipynb`.

## Tech
Python · pandas · scikit-learn · matplotlib · Jupyter