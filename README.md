# Recipe Reviews: Sentiment Analysis and Text Classification

Coursework for the **Machine Learning and Data Mining** module of my MSc Data Science at the University of Salford.

**Questions:** can we predict a review's sentiment from its text, and which recipes get the most negative reviews?

**Data:** the Recipe Reviews and User Feedback dataset from the UCI Machine Learning Repository.

## Approach

1. **Labels from star ratings:** 4–5 stars is Positive (15,482 reviews), 3 is Neutral (490) and 1–2 is Negative (2,208).
2. **Text preprocessing (NLTK):** tokenising, lower-casing, removing stop words and Porter stemming.
3. **Exploration:** sentiment distribution, average stars per sentiment, and review length by sentiment.
4. **Classification:** bag-of-words features (`CountVectorizer`) and a **Multinomial Naive Bayes** classifier, with an 80/20 split.
5. **Lexicon-based sentiment:** scored every review with **VADER** and ranked recipes by their percentage of negative reviews.
6. **Word analysis:** word clouds and the most frequent words for the best- and worst-reviewed recipes.

## Results

| | Precision | Recall | F1 |
|---|---|---|---|
| Positive | 0.88 | 0.97 | 0.92 |
| Negative | 0.52 | 0.27 | 0.35 |
| Neutral | 0.33 | 0.01 | 0.02 |

**Overall accuracy: 0.86.** That figure is mostly the Positive class, which makes up 85% of the test set. The model rarely catches negative reviews and almost never neutral ones. That's the main lesson here: with this much class imbalance, accuracy says little.

**Next steps:** class weighting or resampling, TF-IDF features, and comparing Naive Bayes with logistic regression or a linear SVM on macro F1.

## Files

- `task3.ipynb`: the full workflow

## Tech stack

Python · pandas · NLTK (tokenising, stemming, VADER) · scikit-learn (CountVectorizer, Multinomial Naive Bayes) · WordCloud · Matplotlib · Seaborn
