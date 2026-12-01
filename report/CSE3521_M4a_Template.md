# Amazon Review Sentiment Classification

**Final Project Report | Project Closeout · Milestone 4a**  
**CSE 3521: Survey of AI · Autumn 2026 · Group Gamma**  
**The Ohio State University · Data seed: 44 · Submission: [Date]**  
**GitHub repository:** https://github.com/PowerSixxx/cse3521-sentiment  
**Live application:** https://cse3521-sentiment.streamlit.app  
**Release / commit:** [Version or commit hash]

<!-- AUTHORING GUIDE: Target 8–12 pages excluding appendices. Use complete paragraphs throughout. Replace bracketed prompts and remove unused tables/figures. Figure paths are placeholders; supply the actual files before rendering. Suggested allocation: executive summary 0.5 page; dataset 2 pages; models 3 pages; system 1 page; contributions 1 page; lessons 1 page; references 0.5–1 page. No separate cover page is necessary. -->

## 1. Executive Summary

*Target: 0.5 page*

[Introduce the business or user problem addressed by automated sentiment classification. Explain why manual review analysis is difficult and define the scope of the binary classification system. Identify intended users and the practical decisions the system could support.]

[Summarize the delivered solution, the best-performing model, its held-out macro F1 and improvement over the baseline. Mention the most consequential limitation and the final deployment status. Write this section last so that every claim is supported by the report.]

**Table 1. Final project outcomes**

| Outcome | Final result |
|---|---|
| Best-performing model | [Model] |
| Held-out macro F1 | [Value] |
| Negative-class F1 | [Value] |
| Improvement over baseline | [Percentage points] |
| Application delivery | [Verified deployment status] |

## 2. Dataset and Feature Engineering

*Target: 1–2 pages*

### 2.1 Data source and problem formulation

We use a seed-44 sample of 50,000 Amazon Fine Food Reviews. Reviews rated **1–2 stars** are labeled negative, and reviews rated **4–5 stars** are labeled positive; 3-star reviews are excluded.

[Describe the original dataset, sampling rationale, input fields, target construction and scope. Explain that star ratings are proxy sentiment labels and discuss any resulting label noise or selection bias. Cite the dataset.]

**Table 2. Final dataset composition**

| Dataset stage | Total | Positive | Negative |
|---|---:|---:|---:|
| Initial sample | 50,000 | — | — |
| Final cleaned dataset | — | — | — |
| Training | — | — | — |
| Validation | — | — | — |
| Held-out test | — | — | — |

[Report actual split sizes and class proportions. Explain how the splits were constructed, whether stratification was used, and how leakage was prevented. Clarify any overlap between cross-validation and the training/validation partitions.]

### 2.2 Preprocessing and data quality

[Describe the final preprocessing pipeline in execution order, including HTML handling, contraction normalization, spelling correction, missing values and duplicate handling where implemented. Explain why the transformations preserve sentiment-bearing information, particularly negation. Quantify data removed or modified where measured.]

**Table 3. Representative preprocessing transformations**

| Raw text | Processed text | Rationale |
|---|---|---|
| [Actual example] | [Actual output] | [Reason] |
| [Actual example] | [Actual output] | [Reason] |
| [Actual example] | [Actual output] | [Reason] |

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
| Majority class | — | — | — | — |
| Multinomial NB | — | — | — | — |
| Logistic Regression | — | — | — | — |
| FFNN | — | — | — | — |

[Interpret the differences in aggregate and class-specific performance. Identify the best model according to the primary metric, quantify its improvement in percentage points, and discuss whether the same model is best for both classes. Explain relevant trade-offs in computational cost and interpretability. Avoid attributing performance differences to architecture alone when feature representations also differ.]

### 3.3 Final deep model and training behavior

**Table 7. Final FFNN configuration**

| Component | Configuration |
|---|---|
| Input representation and dimension | [Insert] |
| Hidden layers and units | [Insert] |
| Activation functions / output | [Insert] |
| Loss function / class weighting | [Insert] |
| Optimizer / learning rate | [Insert] |
| Batch size / epochs | [Insert] |
| Dropout / weight decay | [Insert] |
| Early stopping / selection metric | [Insert] |
| Classification threshold | [Insert] |

![Training and validation loss across epochs.](figures/m4_loss_curves.png){width=75%}

[Discuss convergence, generalization, checkpoint selection and the relationship between loss and classification metrics. Explain the model's advantages and limitations relative to classical approaches. If it uses TF-IDF, clarify that it does not directly model token sequences.]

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
