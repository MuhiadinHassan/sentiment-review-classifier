# Review Sentiment Classifier

## 1. Problem statement and motivation

Online reviews often contain short statements of approval or criticism. A reader looking through many reviews may want to group positive and negative statements before examining recurring themes. This project builds a classifier for English review sentences. Its input is one sentence and its output is either positive or negative. A review analyst could use the output to organize material for further reading, while checking individual statements before making decisions.

The project focuses on sentence sentiment because a single review can contain both praise and criticism. A sentence about a product's battery may express a different opinion from a sentence about delivery. The classifier estimates the sentiment of the supplied sentence. It does not identify the aspect being discussed or determine whether the writer is being truthful.

## 2. Dataset and preprocessing

The data comes from the [UCI Sentiment Labelled Sentences dataset](https://doi.org/10.24432/C57604), created by Dimitrios Kotzias and distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It contains sentences selected from Amazon product reviews, IMDb movie reviews and Yelp restaurant reviews. Each source originally contains 1,000 sentences, equally divided between positive and negative labels. The original label 0 denotes negative sentiment and 1 denotes positive sentiment. The source was designed around relatively clear sentiment, so it represents only part of the variety found in everyday reviews.

The exploration script parsed all 3,000 lines without invalid labels or missing text. Sentence lengths ranged from 1 to 71 whitespace separated words, with a mean of 11.83. Cleaning decoded HTML entities, removed markup and normalized whitespace. The script grouped cleaned text without regard to case. It found 21 duplicate rows and no groups with conflicting labels. Keeping one row per group left 2,979 sentences, including 1,491 negative and 1,488 positive examples. The remaining source counts were 987 Amazon, 996 IMDb and 996 Yelp.

Duplicate removal happened before splitting, which prevents the same normalized sentence from appearing in both training and test data. Two stratified splits using random seed 42 produced 1,787 training examples, 596 validation examples and 596 test examples. The training partition supplied the vocabulary and inverse document frequencies. Validation data supported model selection, and the test partition supplied the final evaluation. The split mixes the three domains, so it cannot establish how well the model transfers to an entirely new domain.

Each vectorizer uses word unigrams and bigrams with a minimum document frequency of two. TF-IDF assigns weights based on term frequency and how widely a term occurs across documents. Bigrams can capture local phrases such as “not good” that a single word feature cannot express. The representation still loses much of the sentence structure. One experiment removed English stop words while retaining the negators “not”, “no”, “never” and “nor”. Removing words can reduce common features, but it can also remove useful context and change which bigrams are formed.

## 3. Approaches

Logistic regression learns a weighted combination of TF-IDF features and uses it to estimate the probability of a positive label. It provides a relatively simple linear decision boundary and serves as the first approach. The second version uses the same classifier with the stop word treatment described above. Comparing these versions on the same partitions isolates one preprocessing choice.

Multinomial naive Bayes estimates how strongly features support each class using class frequencies and conditional feature statistics. Its simplifying assumptions make it efficient on sparse text vectors. It can be sensitive to correlated terms, including overlapping bigrams. Linear SVM learns a separating boundary that favors a larger margin between classes. It provides another way to use the same sparse representation, although its default decision scores are not probabilities.

All four pipelines were fitted on the training partition. The selection rule was the highest validation macro F1, which averages the F1 scores of the two classes. This rule gives positive and negative sentences equal importance and balances precision with recall for each class. Selection occurred before computing the test results. The selected pipeline remained fitted on the training partition, preserving the comparison setup.

## 4. Results and discussion

| Approach | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.8020 | 0.7852 | 0.7852 |
| TF-IDF + Multinomial Naive Bayes | 0.8137 | 0.7987 | 0.7986 |
| TF-IDF + Linear SVM | 0.7936 | 0.8054 | 0.8053 |
| TF-IDF + Logistic Regression + stop words | 0.8205 | 0.8154 | 0.8154 |

The stop word version won by the stated validation rule. Its validation macro F1 was 0.8205, compared with 0.8020 for logistic regression without the stop word treatment. On the held-out test set its accuracy was 0.8154. The observed difference supports using this preprocessing in this experiment, although a different split or domain could change the ranking. The full per-class scores and confusion matrices for all approaches are recorded in [metrics.json](results/metrics.json).

For the selected model, negative-class precision, recall and F1 were 0.8032, 0.8356 and 0.8191. Positive-class precision, recall and F1 were 0.8287, 0.7953 and 0.8116. The confusion matrix was `[[249, 49], [61, 237]]` with true classes in rows and predicted classes in columns. Thus 49 negative examples were predicted positive and 61 positive examples were predicted negative. These errors matter when a reviewer wants to find criticism or praise in a larger collection.

## 5. Error analysis and new examples

Five mistakes from the test partition illustrate the model's limits. The examples are drawn from the credited UCI dataset and their original labels are retained.

| Text | Actual | Predicted |
|---|---|---|
| This movie is also revealing. | Positive | Negative |
| It's the one movie that never ceases to interest me, simply because it keeps me alert, as I try to attempt to decipher it's meanings. | Positive | Negative |
| They do not last forever, but is not overly expensive to replace.Easy to operate and the sound is much better than others I have tried. | Positive | Negative |
| I give it 2 thumbs down | Negative | Positive |
| The film lacks any real scares or tension & some of the medical terminology used throughout is a bit iffy to say the least & I say that as an insulin dependant diabetic myself. | Negative | Positive |

The first example contains little explicit sentiment, and “revealing” can have different meanings. The second and third use negation inside an overall favorable statement. The fourth depends on the idiom “thumbs down”, which can be weakly represented when its component features are rare. The last combines criticism of a film with a personal aside. These explanations are interpretations of the text and the representation, since the model does not establish a single cause for each prediction.

Three independently written checks were passed through the saved pipeline. “The headphones sound clear and the battery lasts all day” was predicted positive. “The package arrived broken and the seller never replied” was predicted negative. “The film was slow at first but the ending made me smile” was predicted negative. The last prediction is surprising because the ending expresses approval. The contrast between the beginning and ending is difficult to summarize with a fixed linear combination of local features.

## 6. Limitations and lessons learned

The dataset is small and contains selected sentences with clear labels. Real reviews may be neutral, sarcastic, multilingual or mixed. A binary model must assign one of two classes even when the evidence is ambiguous. The source labels may also reflect a reviewer's interpretation of a sentence that is difficult to recover without surrounding context. A score on this test set therefore gives limited evidence about performance on full reviews.

The shared split makes the approaches comparable, and fitting the vectorizer only on training data avoids leaking vocabulary statistics. Removing duplicate text also reduces an obvious source of inflated evaluation. However, similar phrases may remain across partitions. A useful next experiment would hold out one domain at a time and measure changes in each class's recall. More context, explicit handling of contrast and a review of uncertain predictions could help with difficult sentences. Any new settings should be selected using validation data, with a fresh test set reserved for a final assessment.
