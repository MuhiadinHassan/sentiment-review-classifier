# Review Sentiment Classifier

This English NLP classification project predicts whether a review sentence expresses positive or negative sentiment. It compares four pipelines on the same split of product, movie and restaurant review sentences.

## Dataset

The source is [Sentiment Labelled Sentences, UCI Machine Learning Repository](https://doi.org/10.24432/C57604), donated by Dimitrios Kotzias. The dataset is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite the dataset and the associated paper, Kotzias et al., *From Group to Individual Labels Using Deep Features*, KDD 2015.

The three original text files in `dataset/` contain 3,000 sentences. Each line contains a sentence and a tab separated label, where 0 means negative and 1 means positive. The source domains are Amazon, IMDb and Yelp. The processing script creates a CSV with text, label and domain. It does not use the domain as a model feature.

## Method

The script decodes HTML entities, removes markup, collapses whitespace and removes duplicate text using case insensitive matching. Conflicting labels for the same cleaned text are excluded. The data contained 21 duplicate rows and no missing text or conflicting groups. The resulting 2,979 sentences were split with stratification into 1,787 training, 596 validation and 596 test examples using seed 42.

Each pipeline fits its TF-IDF vocabulary on the training set only. Features are unigrams and bigrams occurring in at least two training documents. The approaches are logistic regression, multinomial naive Bayes, linear SVM, and logistic regression with English stop words removed. The stop word experiment retains `not`, `no`, `never` and `nor` to preserve common negation cues.

The selection rule is the highest validation macro F1. Macro F1 gives both sentiment classes equal weight. The test set is used for final evaluation after the selection.

## Results

| Approach | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.8020 | 0.7852 | 0.7852 |
| TF-IDF + Multinomial Naive Bayes | 0.8137 | 0.7987 | 0.7986 |
| TF-IDF + Linear SVM | 0.7936 | 0.8054 | 0.8053 |
| TF-IDF + Logistic Regression + stop words | **0.8205** | **0.8154** | **0.8154** |

The stop word logistic regression pipeline won on validation macro F1. On the held-out test set it classified 486 of 596 sentences correctly. Its confusion matrix, with true labels as rows and predicted labels as columns in order 0, 1, was `[[249, 49], [61, 237]]`. Per-class precision, recall, F1 and confusion matrices for every approach are in [evaluation.md](results/evaluation.md). Five errors and three new predictions are in [metrics.json](results/metrics.json).

The model can miss idioms and mixed opinions. For example, it predicted negative for the new sentence about a slow film with a pleasing ending. Predictions are intended for short English sentences and may not generalize to long reviews or other languages.

## Run locally

Use Python 3.12 from the repository root. The requirements pin the library versions used to train the saved model.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/data_processing.py
python src/train.py
python src/predict.py "The package arrived broken and the seller never replied."
```

Training recreates `models/best_model.joblib`, `results/metrics.json`, `results/comparison.md` and `results/evaluation.md`. Only the selected pipeline is saved. The model file contains its fitted vectorizer and classifier. Prediction applies the same text cleaning before using the pipeline. If the installed scikit-learn version differs from the one used to save the model, run training again before prediction.

The three sanity checks produced these predictions.

| New text | Prediction |
|---|---|
| The headphones sound clear and the battery lasts all day. | Positive |
| The package arrived broken and the seller never replied. | Negative |
| The film was slow at first but the ending made me smile. | Negative |

Read [project_paper.md](project_paper.md) for the project discussion and error analysis.
