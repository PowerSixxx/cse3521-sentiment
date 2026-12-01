# Amazon Review Sentiment Classification

**Final Project Report | Project Closeout · Milestone 4a**  
**CSE 3521: Survey of AI · Autumn 2026 · Group Gamma**  
**The Ohio State University · Data seed: 44 · Submission: [Date]**  
**GitHub repository:** https://github.com/PowerSixxx/cse3521-sentiment  
**Live application:** https://cse3521-sentiment.streamlit.app  
**Release / commit:** [Version or commit hash]

<!-- AUTHORING GUIDE: Target 8–12 pages excluding appendices. Use complete paragraphs throughout. Replace bracketed prompts and remove unused tables/figures. Figure paths are placeholders; supply the actual files before rendering. Suggested allocation: executive summary 0.5 page; dataset 2 pages; models 3 pages; system 1 page; contributions 1 page; lessons 1 page; references 0.5–1 page. No separate cover page is necessary. -->

## 1. Executive Summary

As a global user experience manager for Amazon online retail, one of the largest challenges we face is being able to determine what words correlate to either a poor or excellent experience for a product en masse. More precisely, if a product is reviewed poorly, was it a result of poor product design or did the user provide a poor review due to damage during shipment? We can use this information to target business improvements across various business segments, logistics, product management, and user-experience design. A traditional approach utilizing analysts to manually conduct analysis is no longer sufficient for our business scale, the quantity of reviews across all of our products does not allow for accurate assessment. Instead, we implemented and tested multiple model types to determine which would work best for our needs. With accuracy being our number one decision driver. We aim to automate the process of determining what users seek the most in a product, or are dissatisfied by the most. 

Based on our experiments, an TF-IDF + FFNN model approach would work the best for our business needs. This model is training on our internal review data, it predicts whether a given review or sentence is either positive or negative sentiment. Removal or the addition of keywords within a sentence will recalculate results, helping determine what words push results in either direction.

**Table 1. Final project outcomes**

| Outcome | Final result |
|---|---|
| Best-performing model | TF-IDF + FFNN |
| Held-out macro F1 | 0.8776 |
| Accuracy | 0.9313 |

## 2. Dataset and Feature Engineering

*Target: 1–2 pages*

### 2.1 Data source and problem formulation

Our data comes from the Amazon Fine Food Reviews dataset (McAuley & Leskovec, 2013), distributed through Kaggle by the Stanford Network Analysis Project. It contains 568,454 reviews written between 1999 and 2012. Each review has a free-text body (`Text`), a short title (`Summary`), a 1–5 star rating (`Score`), product and user identifiers, a timestamp and helpfulness votes. Following the course setup, we work from a 50,000-review random sample drawn with seed 44 (`df.sample(n=50000, random_state=44)`). This keeps training and hyperparameter search fast enough to run on a laptop, and the fixed seed means every team member works with exactly the same rows. Our sample covers 20,791 products and 40,274 reviewers, with reviews dated January 2000 to October 2012. The model input is the review body only. `Summary` is cleaned but not used as a feature.

We frame the task as binary sentiment classification. Reviews rated **1–2 stars** are labeled *negative* and reviews rated **4–5 stars** are labeled *positive*. The 3,803 three-star reviews (7.6% of the sample) are excluded. Star ratings are only a *proxy* for the sentiment expressed in the text, so the labels contain some noise. A reviewer may give four stars while describing a damaged shipment, or give two stars to a product they praise but found overpriced. Excluding three-star reviews removes the most ambiguous cases. That makes the task cleaner, but it also means our test scores overstate how well the models would do on all reviews, mixed-opinion ones included. The data also carries selection bias. Reviewers choose to write a review, and ratings are skewed toward five stars (31,743 of 50,000 sampled reviews), so negative reviews are the minority class (16.0% after cleaning). All reviews also come from a single domain (food, beverages and pet food on Amazon). For these reasons we report macro-averaged metrics and negative-class F1 alongside accuracy, and we do not assume the models transfer to other product categories.

**Table 2. Final dataset composition**

| Dataset stage | Total | Positive | Negative |
|---|---:|---:|---:|
| Initial sample (seed 44) | 50,000 | 38,786 | 7,411 |
| Final cleaned dataset | 42,848 | 35,994 (84.0%) | 6,854 (16.0%) |
| Training (classical models, incl. 3-fold CV) | 34,278 | 28,795 (84.0%) | 5,483 (16.0%) |
| &nbsp;&nbsp;FFNN training portion | 29,993 | 25,195 (84.0%) | 4,798 (16.0%) |
| &nbsp;&nbsp;FFNN validation portion | 4,285 | 3,600 (84.0%) | 685 (16.0%) |
| Held-out test | 8,570 | 7,199 (84.0%) | 1,371 (16.0%) |

*The initial sample also contains 3,803 three-star reviews, which are excluded. The FFNN rows are a subdivision of the training row, not additional data.*

The cleaning script assigns the train/test split once and stores it in a `split` column of the cleaned dataset, so every model and notebook reads the same partition rather than re-splitting. We use a stratified 80/20 split (scikit-learn's `train_test_split`, seed 44; Pedregosa et al., 2011). Stratification keeps the 84/16 class ratio identical in every partition. The 8,570-review test set is used only once per model, for the final scores reported in Section 3. All tuning happens inside the 34,278 training reviews. The classical models select hyperparameters with 3-fold cross-validation on the training set, and their vectorizers are fit inside each fold through a scikit-learn `Pipeline`, so held-out folds never contribute vocabulary or IDF weights. The FFNN further divides the training set into a 29,993-review training portion and a stratified 4,285-review validation portion (12.5% of training, seed 44). It fits its TF-IDF vectorizer on the training portion only and uses the validation loss for early stopping (patience 5). The cleaning script also flags a 3,428-review validation slice of the training set (`is_val`). We used it only for the tokenizer comparison in Section 2.3, so that design choice was also made without the test set. Leakage through duplicate text is addressed during cleaning (Section 2.2). After all corrections, no test review's text also appears in the training set.

### 2.2 Preprocessing and data quality

All cleaning logic lives in one module, `scripts/preprocessing.py`. The cleaning script uses it to build the training data, and the Streamlit app applies the same `preprocess()` function to every review a user submits, so new reviews reach the models in the same form as the training text. The pipeline runs in the following order:

1. **Missing values.** No sampled review is missing `Text` or `Score`, so nothing is dropped at this step. Two reviews lack a `Summary` and two lack a `ProfileName`. Neither field is a model input, so those rows are kept.
2. **Neutral reviews.** The 3,803 three-star reviews are removed (Section 2.1), leaving 46,197.
3. **HTML and whitespace.** 13,047 sampled reviews (26.1%) contain HTML tags, almost all `<br />` line breaks, and 171 contain HTML entities such as `&#9829;`. We decode entities, replace tags with a space and collapse repeated whitespace. Markup is not language, and left in place it would turn into meaningless tokens such as `br`.
4. **Duplicates.** The same review text often appears several times because Amazon shows one review on every size or flavor variant of a product. 6,087 reviews fall into 2,738 groups of identical text. In every group a single reviewer wrote all the copies, and 2,736 of the groups span more than one product ID. We keep the first copy and drop 3,349 duplicates. This runs *before* the split, so the same review cannot appear in both training and test data. No duplicate group had conflicting labels. 42,848 reviews remain, with no empty texts.
5. **Labels and split**, as described in Section 2.1.
6. **Quote normalization.** Curly apostrophes are converted to straight ones so that `don’t` and `don't` become the same token. This changed no reviews in our sample, which already uses straight apostrophes, but it matters for text pasted into the app.
7. **Spelling and contraction correction.** First, a hand-written list fixes contractions written without an apostrophe (`dont → don't`, `cant → can't`, `thats → that's`) and common misspellings (1,343 edits). Second, a dictionary corrector (pyspellchecker; Barrus, 2024) makes another 5,551 edits, for example `flavour → flavor`, `definately → definitely` and `protien → protein`. The dictionary corrector is deliberately conservative. It only changes words of at least five letters that are not in its English dictionary. It acts only when there is exactly one candidate within one edit, and that candidate is a common word (frequency of at least 100 in the dictionary's word list) at least 20 times more frequent than the original word. It never changes URLs, contractions, a protected list of negations and sentiment words (`not`, `never`, `disappointed`, `delicious`, …) or a short allow-list of 17 brand and food terms (`keurig`, `stevia`, `gluten`, …). Words with several plausible corrections (8,926) or no candidate (13,377) are left unchanged. In total 6,894 words in 5,034 reviews (11.7%) are changed, and every change is logged to an audit file. The average review length is unchanged, at 78.2 words (median 55).
8. **Negation commas.** A comma directly after a negation is removed (`don't, like → don't like`), which affected 74 reviews.

These steps are designed to keep the words that carry sentiment, especially negation. We do not remove stopwords, so `not`, `no` and `never` remain available as features. We do not strip punctuation either. The classical models' tokenizers ignore it anyway, and keeping it leaves emphasis such as `!!!` and the apostrophe in `can't` for any model that can use them. Contraction normalization collapses every spelling of a negation (`dont`, `don’t`, `don't`) into a single token. Without it, the negation signal would be split across several rare features. Words shorter than five letters are never corrected, so negations and informal shorthand (`u`, `lol`, `omg`) are untouched. Informal language is rare in this data: abbreviations make up 0.047% of tokens, elongated words such as `sooo` make up 0.024%, and only 4.49% of reviews contain either. For that reason we did not build a separate slang normalizer.

The audit log shows that the dictionary corrector is not error-free. It changes some brand and food names that are not in its English dictionary into similar real words. Among the 60 most frequent correction pairs, 20 are wrong in this way and account for 592 edits, including `oolong → oblong` (99), `Similac → similar` (69), `Truvia → trivia` (40), `porcini → porcine` (12) and `dogfood → dogwood` (14). We found one sentiment-bearing error: the misspelling `dispointed` became `disjointed` instead of `disappointed`. The other errors are product nouns, and the same mapping is applied to training data, test data and app input, so we expect their effect on classification to be small. Still, they change the meaning of the text, and a larger protected vocabulary of brand and ingredient names would be the first improvement to this step.

**Table 3. Representative preprocessing transformations**

| Raw text (excerpt from our sample) | Processed text | Rationale |
|---|---|---|
| "It's got a great taste.`<br />`You don't feel like you are eating junk food.`<br /><br />`I recommend giving this a try." | "It's got a great taste. You don't feel like you are eating junk food. I recommend giving this a try." | HTML line breaks are replaced with a space so they do not become tokens or merge words together. |
| "my first time with protien shakes and the first one didnt go down well … Ive been doing 2 scoops" | "my first time with protein shakes and the first one didn't go down well … I've been doing 2 scoops" | Fixes a clear typo and restores missing apostrophes, so `didn't` matches the standard negation token. |
| "Most kids like them, a few kids  don't, but I think they're great!" | "Most kids like them, a few kids don't but I think they're great!" | Collapses repeated whitespace and removes the comma after a negation, keeping it next to the following words. |
| "I just fell in love with Oolong tea…" | "I just fell in love with Oblong tea…" | Failure case: a product name missing from the dictionary is changed to a similar real word (see text). |

For Section 7 (References), replacing the dataset placeholder line:

- McAuley, J., & Leskovec, J. (2013). From amateurs to connoisseurs: Modeling the evolution of user expertise through online reviews. *Proceedings of the 22nd International Conference on World Wide Web (WWW '13)*, 897–908. Dataset: Amazon Fine Food Reviews, Stanford Network Analysis Project, https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
- Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Barrus, T. (2024). *pyspellchecker* (Version 0.9.1) [Computer software]. https://github.com/barrust/pyspellchecker

### 2.3 Feature representation and final design decisions

[Explain the Bag-of-Words and TF-IDF representations, including n-gram ranges, vocabulary sizes, frequency cutoffs and normalization where applicable. Discuss the trade-offs between count-based and weighted features, sparsity, computational cost, and the limited representation of word order.]

**Table 4. Final feature configurations**

| Component | Bag-of-Words | TF-IDF |
|---|---|---|
| Models using representation | [Insert] | [Insert] |
| N-gram range | — | — |
| Minimum document frequency | — | — |
| Maximum features | — | — |
| Actual feature dimension | — | — |
| Weighting / normalization | — | — |

[Justify the final representation choices using observed results or architectural reasoning, distinguishing the two. Confirm that vectorizers were fitted only on the appropriate training data and reused for inference.]

## 3. Models and Results

*Target: 2–3 pages*

### 3.1 Classical Machine Learning Models

For this project, I worked on implementing two different classical machine learning models. I worked with Multinomial Naive Bayes and Logistic Regression to classify Amazon food reviews as either positive or negative.

For the Multinomial Naive Bayes model, I used Bag of Words to convert the review text into numerical features. This allowed the model to classify reviews based on the frequencies of words and phrases. I used cross-validation to tune the model and found that the best alpha value was 0.5.

For Logistic Regression, I used TF-IDF features. This considers the importance of words within a review compared to the rest of the dataset. I also used GridSearchCV to test different regularization strengths and class weights. The best settings were C = 10 and balanced class weights.

Both models were evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

### 3.2 Final model comparison

A majority-class baseline was used to compare these models, which always predicts positive sentiment.


| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Majority Class | 0.8400 | 0.4200 | 0.5000 | 0.4565 |
| Multinomial Naive Bayes | 0.9177 | 0.8397 | 0.8695 | 0.8535 |
| Logistic Regression | 0.9286 | 0.8597 | 0.8855 | 0.8718 |
| Feedforward Neural Network | 0.9313 | 0.8643 | 0.8906 | 0.8766 |


After both classical models were trained, Logistic Regression achieved an accuracy of 92.86% compared to 91.77% for Naive Bayes. Logistic Regression also had a higher macro F1-score of 0.8718 compared to 0.8535 for Naive Bayes.

This demonstrates how Logistic Regression performed a little bit better overall. One possible reason is that TF-IDF gives more importance to useful words, while Logistic Regression learns how strongly those features relate to positive versus negative sentiment.

The Logistic Regression model correctly classified 1,127 of the 1,371 negative reviews in the test set, while Naive Bayes correctly classified 1,095. This illustrates how Logistic Regression was also slightly better at identifying negative sentiment.

Both models performed well, but Logistic Regression was the better-performing classical model for our project.

**Table 6. Class-specific performance**

| Model | Positive F1 | Negative precision | Negative recall | Negative F1 |
|---|---:|---:|---:|---:|
| Majority class | 0.91 | 0.00 | 0.00 | 0.00 |
| Multinomial NB | 0.95 | 0.71 | 0.80 | 0.75 |
| Logistic Regression | 0.96 | 0.76 | 0.82 | 0.79 |
| FFNN | 0.96 | 0.76 | 0.83 | 0.80 |

Table 6 offers a performance review across all models specifically testing against negative sentiment review error. This specific breakdown highlights which model is the most suitable for business needs where focus on negative sentiment is prioritized. Our approach focused on maximizing macro F1 score which is optimized between both positive and negative sentiment. The models can be tuned to have higher weights for negative sentiment by adjusting decision boundaries. A typical neutral decision boundary would be 0.5; however, with a disproportionate quantity of positive reviews, the decision boundary can be optimized accordingly. One notable improvement of the FFNN model versus the logistic regression model is its ability have a near identical positive F1 score while also improving negative recall and negative F1 scores slightly. The FFNN model offers marginal improvement without sacrificing positive sentiment accuracy. 

### 3.3 Final deep model and training behavior

**Table 7. Final FFNN configuration**

| Component | Configuration |
|---|---|
| Input representation and dimension | TF-IDF feature vectors; dimension determined by the fitted vocabulary size |
| Hidden layers and units | 2 fully connected hidden layers with 64 and 32 neurons, respectively |
| Activation functions | 	ReLU for both hidden layers; sigmoid for output probability during inference |
| Output layer | Single neuron producing a binary classification logit; classification threshold of 0.50 |
| Loss function | Class-weighted binary cross-entropy with logits (BCEWithLogitsLoss), using balanced class weights |
| Optimizer and learning rate | AdamW optimizer with a learning rate of 0.0001 |
| Batch size and epochs | Batch size of 256; maximum of 50 epochs |
| Regularization / early stopping | Dropout of 30% and 20% for the respective hidden layers; weight decay of 0.074989421; early stopping with a patience of 5 epochs based on validation loss |

![Figure 1. Training and validation loss curves](figures/ffnn_loss_curves.png){width=80%}

Design Choices:
1. TF-IDF feature vectors: For presentation and consistency purposes, we wanted to utilize an existing TF-IDF approach utilized in combination with logistic-regression in order to accurately interpret cost benefits between models.
2. Hidden Layers & Units: Generally, the design choice was to keep the width and depth small as the FFNN complexity is minimal with a TF-IDF approach. A simpler approach is easier to compute, also based on hyperparameter search data, two hidden layers is most effective.
3. Activation Functions: ReLU allows for non-linear relationship decision boundaries and sigmoid output provides an interpretable result.
4. Output layer: We kept the binary classification generic, we did not want to penalize or encourage the boundary towards negative or positive sentiment.
5. Loss function: This loss functions penalized negative sentiment that is predicted incorrectly heavier. This is done as there is a significant imbalance between positive and negative sentiment.
6. Optimizer and learning rate: Hyperparameter search tuned result. Learning rate kept small to not overshoot configuration initially, AdamW optimizer allows for adaptive learning rates.
7. Batch size and epochs: Hyperparameter search tuned result.
8. Regularization / early stopping : Hyperparameter search tuned result.
   

**Advantage:** 

The most substantial improvement to a FFNN approach over classical models for our application would be the ability for FFNN models to learn patterns in non-linear relationships. This is most significant when meaning from reviews is derived by words in context, rather than words on their own. However, the practical benefit of this feature depends on the data. If the majority of the reviews have positive sentiment, and utilize language that is not bound to context. Then the practical benefit of the model would be low as the relationship is generally linear. However, in our application, there were a few cases of language bound to context. An improvement to false predictions is visible by the corresponding confusion matrix relative to other model matrices. 

**Limitation:** 

The largest drawback to this approach would be the initial compute cost of hyperparameter tuning. The model is heavily reliant on tuned hyperparameters. For example, the FFNN approach can easily result in overfitting due to the ability for FFNN to adapt to non-linear patterns. It is crucial to add dropout between each hidden layer to generalize the model. Tweaking these parameters can be costly as dropout is one of many parameters, and the total combinations that exist is large. 

### 3.4 Error analysis and limitations

I also looked over incorrectly classified reviews to understand where the models had their weak points. Some of these reviews contained negative and positive language, which made it difficult to identify which sentiment category they fell into.

For example, one negative review described the idea of a product as great but later explained how the reviewer did not really like the product. Another positive review mentioned a problem with the expiration date but still described the product positively.

These examples show how mixed opinions can make sentiment classification more difficult overall.

Another possible issue is negation. Phrases such as "not very good" contain positive words like "good," but still have a negative sentiment. Since Naive Bayes primarily relies on word frequencies, it can struggle with the context of these phrases.

One other limitation was the imbalance between positive and negative reviews in the dataset. Since most reviews were positive, a model could achieve high accuracy without identifying every negative review. This is why we also used macro F1-score and negative-class recall when comparing performance.
**Table 8. Representative held-out classification errors**

| Review excerpt | True / predicted | Model | Observed failure pattern |
|---|---|---|---|
| [Actual example] | [Labels] | [Model] | [Analysis] |
| [Actual example] | [Labels] | [Model] | [Analysis] |
| [Actual example] | [Labels] | [Model] | [Analysis] |

[Discuss evidence of difficulties with negation, mixed sentiment, sarcasm, rare vocabulary or ambiguous labels only where observed. Explain the implications of class imbalance, domain specificity and the exclusion of neutral reviews. Conclude with why the selected model is appropriate for the intended application and what its predictions should not be used to infer.]

## 4. System Description

*Target: 1 page*

### 4.1 Delivered application and architecture

We packaged the whole pipeline into a Streamlit web application, deployed on Streamlit Community Cloud at https://cse3521-sentiment.streamlit.app. It is built for non-technical users, such as a seller, a product manager or a customer-support lead, who want to know how a customer feels about a product without reading every review. The user enters one free-text English food review, and the app returns a positive or negative prediction from each of our three trained models side by side. The models are Multinomial Naive Bayes on Bag-of-Words counts, Logistic Regression on TF-IDF weights, and the Feedforward Neural Network on TF-IDF weights. Every model was trained on the same seed-44 training split and is scored on the same held-out test set.

The entry point is `app.py`, which organizes the interface into three tabs: *Live prediction*, *Model performance* and *About the data*. Figure 2 shows how a prediction is produced. First, the raw review passes through `preprocess()` in `scripts/preprocessing.py`. This is the same function the cleaning script used to build the training text: it removes HTML entities and tags, normalizes typographic quotes, applies the conservative spelling and contraction corrections, and removes commas that directly follow a negation. Second, each model turns the cleaned text into features with its *own* vectorizer, which was fitted on the training data only and saved together with the classifier. The two classical models are stored as complete scikit-learn `Pipeline` objects (`models/naive_bayes_bow.joblib` and `models/logreg_tfidf.joblib`, each a 50,000-feature unigram + bigram vectorizer followed by the classifier). The FFNN is stored as a bundle (`models/ffnn_complete.joblib`) that holds its fitted TF-IDF vectorizer, the PyTorch weights and the architecture settings. `scripts/ffnn_model.py` rebuilds the 50,000 → 64 → 32 → 1 network from this bundle and gives it the same `predict_proba` / `classes_` interface as the scikit-learn pipelines, so the app treats all three models identically. Because the app reuses the training-time cleaning function and the saved vectorizers, it never refits anything on user input. A new review is therefore represented exactly as a training review would be. All models are loaded once and cached with `st.cache_resource`, so each prediction takes only a few milliseconds per model on a laptop CPU.

![Final application architecture: input, preprocessing, feature transformation, model inference and output.](figures/m4_system_architecture.png){width=85%}

### 4.2 User experience

![Deployed Streamlit interface showing an example prediction (Live prediction tab, "Mixed" example).](figures/m4_app_interface.png){width=80%}

A typical interaction takes a few seconds. On the *Live prediction* tab, the user either types or pastes a review into the text box or clicks one of four example buttons (*Positive*, *Negative*, *Mixed* and *Negation*), which fill the box with a prepared review. A review can also be passed in the URL (`?review=...`), which makes it easy to share a demo link. When the user clicks **Predict sentiment**, the app shows one column per model. Each column displays the predicted label with its confidence (for example, "Negative · 96.3% confident") and a bar showing P(positive). The app does not ask the user to choose a model: all three always run, because comparing them is part of what the app communicates.

Figure 3 shows the *Mixed* example ("The flavor is great, but the package arrived crushed and half of the cookies were broken."). All three models predict negative, but with very different confidence: Naive Bayes 96.3%, the FFNN 81.7% and Logistic Regression only 63.1%. For the two linear models, an expandable **"Why?"** panel lists the five words or phrases that pushed the prediction most strongly toward each class. For Naive Bayes, a word's push is its count multiplied by the log-ratio of P(word | positive) to P(word | negative); for Logistic Regression, it is the word's TF-IDF weight multiplied by its coefficient. Here, both models credit "great" and "is great" toward positive. Naive Bayes is pulled toward negative mainly by "crushed and", "were broken" and "broken", while Logistic Regression is pulled toward negative by the bigram "great but" and by "broken". The bigram "great but" is a small example of word order captured by n-grams: the praise is followed by a complaint. This lets a non-technical user see *why* a model decided as it did. The FFNN has no per-word weights, so its column shows only the prediction, which is a direct, visible example of the interpretability trade-off discussed in Section 3. If the models disagree, the app displays a warning that mixed or sarcastic reviews are where our models struggle most. A final panel shows the cleaned text the models actually received.

The *Model performance* tab presents the comparison table from Section 3 (accuracy, macro precision, macro recall, macro F1 and training time on the 8,570-review test set, with the best macro F1 highlighted) and a confusion matrix for each model. These values are read from `models/model_metrics.json`, which `scripts/export_metrics.py` regenerates after retraining, so the app cannot drift from the reported results. The *About the data* tab explains the dataset, the label scheme, why we use macro F1 under class imbalance, and the known weak spots in plain language, alongside the star-rating distribution chart. A sidebar lists the loaded models and the active cleaning function.

### 4.3 Deployment and handover

| Deliverable | Location / status |
|---|---|
| Live application | https://cse3521-sentiment.streamlit.app (Streamlit Community Cloud; redeploys automatically on every push to `main`) |
| Source repository | https://github.com/PowerSixxx/cse3521-sentiment |
| Final release / commit | `main` branch, commit `[insert final hash at submission]` |
| Reproduction instructions | `README.md` (sections "Run the app locally" and "Reproduce our results"); `data/README.md` for data download; Appendix A |
| Model artifacts | Committed in `models/` (about 17 MB in total): `naive_bayes_bow.joblib`, `logreg_tfidf.joblib`, `ffnn_complete.joblib`, `model_metrics.json`. No download or retraining is needed to run the app. |
| Known operational limitations | English text only; binary output with no neutral class; the FFNN shows no word-level explanation; the free Community Cloud tier puts the app to sleep after inactivity, so the first visit can take up to a minute to wake it. |

The deployed app runs on Streamlit Community Cloud from the `main` branch with Python 3.12, using `app.py` as the entry point and the pinned dependencies in `requirements.txt`. To keep the deployment small, `requirements.txt` installs the CPU-only PyTorch build on Linux instead of the default build, which includes about 2 GB of CUDA libraries the free tier cannot use. Because the model files are committed to the repository, the app needs neither the dataset nor a training step at start-up.

We validated the application in three ways. First, we checked that the predictions the app shows match the saved models: running the same cleaned text through each pipeline outside Streamlit gives the same probabilities, for example the 96.3% / 63.1% / 81.7% negative confidences on the *Mixed* example. Second, we ran the app headlessly with Streamlit's `AppTest` to confirm that all three models load, that the shared `preprocess()` function is active, and that a review produces a prediction from every model without errors. Third, we checked the four example buttons, empty input and model disagreement by hand in the deployed app. <!-- TODO Baowen: confirm on the live URL after the app fix is pushed --> During the final data refresh we also found and fixed a training-serving mismatch. After the cleaning code moved into `scripts/preprocessing.py`, the app's old import of the cleaning script failed silently, so the app fell back to basic HTML/whitespace cleaning. The app now imports `preprocess()` directly, checks at start-up that it really normalizes contractions, logs a warning if it has to fall back, and displays the active cleaning function in the sidebar, so this kind of mismatch would be visible immediately.

One inconsistency remains. The retrained classical models use the contraction-preserving `TOKEN_PATTERN` from `scripts/preprocessing.py`, which keeps "don't" as one token. The FFNN's saved TF-IDF vectorizer still uses scikit-learn's default token pattern, which splits "don't" into "don" and drops the "t", so the FFNN loses some negation information at tokenization. Retraining the FFNN with the shared token pattern is listed as future work in Section 6.

A new maintainer can run the app with `pip install -r requirements.txt` followed by `streamlit run app.py` (it opens at `http://localhost:8501`). To reproduce the results from scratch, they download the Kaggle CSV into `data/`, run `scripts/clean_reviews_script_final.py` to rebuild the seed-44 sample, cleaned text and shared splits, rerun the notebooks to retrain the models, and run `python scripts/export_metrics.py` to refresh the metrics shown in the app. Adding a new model requires saving it to `models/` and adding one line to the `MODELS` dictionary in `app.py`. The full commands are listed in Appendix A.

## 5. Individual Contributions

*Target: 0.5–1 page*

**Baowen Liu — App Engineer.** As the App Engineer, I built and deployed our Streamlit application (`app.py`). In M1, I set up the GitHub repository structure, the README, the data download instructions (`data/README.md`) and the first `requirements.txt`, and drafted the project charter. In M2, I added the TF-IDF representation and the feature visualizations (top terms and the SVD scatter plot) to `notebooks/feature_engineering.ipynb`, built the first app skeleton with live Naive Bayes predictions, and wrote the updated timeline and progress log. In M3, I expanded the app into its three tabs: side-by-side live predictions with confidence scores, the "Why?" word-contribution panels for Naive Bayes and Logistic Regression, and a warning when the models disagree; the model performance tab; and the About-the-data tab. I wrote `scripts/export_metrics.py` so that the performance tab reads the same test-set metrics we report, and `scripts/ffnn_model.py` so that Andrew's PyTorch FFNN could be served through the same interface as the scikit-learn pipelines. I then deployed the app to Streamlit Community Cloud, switching to a CPU-only PyTorch build so that it fits the free tier. For M4, I tested the app end to end, created the system architecture figure and wrote Section 4 of this report.

**Henry Benner — ML Engineer (classical).** As the Classical Machine Learning Engineer, I developed and maintained notebooks/classical_models.ipynb for our project. I worked on implementing a majority-class baseline, Multinomial Naive Bayes using Bag of Words, and Logistic Regression using TF-IDF features. I trained and tuned both models using cross-validation and evaluated their performance using accuracy, precision, recall, F1-score, and confusion matrices. I also examined incorrectly classified reviews and compared the performance of both classical models. Lastly, I stored the trained models as .joblib files so they could be used in our Streamlit application.

**Tarun Shivakumar — Data Engineer and Analyst / Writer.** [Describe specific completed data engineering, reproducibility, analysis and report contributions. Identify concrete deliverables.]

**Andrew Kobasko — Project Lead and ML Engineer (deep).** [Describe specific completed preprocessing, FFNN development, experimentation, evaluation, coordination and report contributions. Identify concrete deliverables.]

<!-- Confirm roles and completed work with each member. Use one short paragraph per member, covering the entire project rather than only the last milestone. -->

## 6. Lessons Learned and Future Work

*Target: 0.5–1 page*

### 6.1 Project retrospective

( Henry) Throughout this project, I learned how different text representations and machine learning models can affect sentiment classification. One of the big things that I noticed was that accuracy alone does not always show exactly how well a model can perform, especially when the dataset contains more positive reviews than negative reviews.

On top of this, I learned how hyperparameter tuning can help improve a model's performance. By comparing Naive Bayes and Logistic Regression, I was able to see how different approaches can produce varying results using the same dataset.
### 6.2 Recommended next steps

(Henry) If I had more time, I would experiment with more feature representations and hyperparameter settings. I would also focus on improving how the models handle negation and reviews containing positive and negative language together.

[Close with a concise assessment of what the project delivered, its demonstrated value and the conditions under which the system is suitable for use.]

## 7. References

[Use one consistent citation style throughout. Cite the dataset, papers, algorithms, libraries and documentation actually relied upon. Ensure all in-text citations have matching references.]

- Amazon Fine Food Reviews. [Complete dataset citation]. https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
- [Author(s). (Year). Title. Publication. DOI or URL.]
- [Software author or organization. (Year/version). Documentation title. URL.]

\newpage

## Appendix A. Reproducibility and Technical Handover

[Optional; excluded from the main page count. Confirm all commands and paths against the final repository.]

```bash
git clone https://github.com/PowerSixxx/cse3521-sentiment.git
cd cse3521-sentiment
pip install -r requirements.txt
streamlit run app.py
```

| Step | Final instruction / repository file |
|---|---|
| Environment | [Python version and dependencies] |
| Data acquisition | [Download and storage path] |
| Sampling and preprocessing | [Script, seed and command] |
| Dataset splitting | [Script and seed] |
| Classical model training | [Command or notebook] |
| FFNN training | [Command or notebook] |
| Evaluation | [Command or notebook] |
| Model artifact retrieval | [Path or instructions] |

## Appendix B. Supplementary Experimental Results

[Include additional hyperparameter trials, threshold experiments, ablation results, full classification reports or training curves. Reference relevant appendix items from the main report. Do not introduce unsupported conclusions.]

| Experiment | Configuration change | Validation macro F1 | Validation negative F1 |
|---|---|---:|---:|
| [Baseline] | [Configuration] | — | — |
| [Trial] | [Change] | — | — |

## Appendix C. Additional Application Documentation

[Include additional screenshots, deployment instructions or known issues if useful for handover. Remove this appendix if unnecessary.]
