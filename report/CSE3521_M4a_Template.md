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

### 3.1 Experimental design and evaluation criteria

[Describe the majority-class baseline, Multinomial Naive Bayes, Logistic Regression and Feedforward Neural Network (FFNN), plus any additional models actually trained. Explain hyperparameter selection, validation procedures, class imbalance handling and threshold selection. Define macro F1 as the primary metric if retained, and explain why accuracy alone is insufficient. Confirm that the held-out test set was not used for model selection, if true.]

### 3.2 Final model comparison

**Table 5. Model performance on the common held-out test set**

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Training time (s) |
|---|---:|---:|---:|---:|---:|
| Majority class | — | — | — | — | — |
| Multinomial NB (BoW) | — | — | — | — | — |
| Logistic Regression (TF-IDF) | — | — | — | — | — |
| FFNN | — | — | — | — | — |

[Bold the best result in each metric column. Specify hardware, timing boundaries, metric averaging and whether tuning time is included. Add rows for any other evaluated models.]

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

![Confusion matrices for the final models on the held-out test set.](figures/m4_confusion_matrices.png){width=90%}

[Compare false positives and false negatives, emphasizing shared failure patterns and differences between models. Describe how misclassified examples were selected and distinguish illustrative examples from systematically measured error frequencies.]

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

The entry point is `app.py`, which organizes the interface into three tabs: *Live prediction*, *Model performance* and *About the data*. Figure 3 shows how a prediction is produced. First, the raw review passes through `preprocess()` in `scripts/preprocessing.py`. This is the same function the cleaning script used to build the training text: it removes HTML entities and tags, normalizes typographic quotes, applies the conservative spelling and contraction corrections, and removes commas that directly follow a negation. Second, each model turns the cleaned text into features with its *own* vectorizer, which was fitted on the training data only and saved together with the classifier. The two classical models are stored as complete scikit-learn `Pipeline` objects (`models/naive_bayes_bow.joblib` and `models/logreg_tfidf.joblib`, each a 50,000-feature unigram + bigram vectorizer followed by the classifier). The FFNN is stored as a bundle (`models/ffnn_complete.joblib`) that holds its fitted TF-IDF vectorizer, the PyTorch weights and the architecture settings. `scripts/ffnn_model.py` rebuilds the 50,000 → 64 → 32 → 1 network from this bundle and gives it the same `predict_proba` / `classes_` interface as the scikit-learn pipelines, so the app treats all three models identically. Because the app reuses the training-time cleaning function and the saved vectorizers, it never refits anything on user input. A new review is therefore represented exactly as a training review would be. All models are loaded once and cached with `st.cache_resource`, so each prediction takes only a few milliseconds per model on a laptop CPU.

![Final application architecture: input, preprocessing, feature transformation, model inference and output.](figures/m4_system_architecture.png){width=85%}

### 4.2 User experience

![Deployed Streamlit interface showing an example prediction (Live prediction tab, "Mixed" example).](figures/m3_app_main.png){width=80%}

A typical interaction takes a few seconds. On the *Live prediction* tab, the user either types or pastes a review into the text box or clicks one of four example buttons (*Positive*, *Negative*, *Mixed* and *Negation*), which fill the box with a prepared review. A review can also be passed in the URL (`?review=...`), which makes it easy to share a demo link. When the user clicks **Predict sentiment**, the app shows one column per model. Each column displays the predicted label with its confidence (for example, "Negative · 98.2% confident") and a bar showing P(positive). The app does not ask the user to choose a model: all three always run, because comparing them is part of what the app communicates.

Figure 4 shows the *Mixed* example ("The flavor is great, but the package arrived crushed and half of the cookies were broken."). All three models predict negative, but with very different confidence: Naive Bayes 98.2%, the FFNN 81.7% and Logistic Regression only 63.9%. For the two linear models, an expandable **"Why?"** panel lists the five words or phrases that pushed the prediction most strongly toward each class. For Naive Bayes, a word's push is its count multiplied by the log-ratio of P(word | positive) to P(word | negative); for Logistic Regression, it is the word's TF-IDF weight multiplied by its coefficient. Here, "great" and "is great" pull toward positive, while "crushed", "broken" and the bigram "great but" pull toward negative. This lets a non-technical user see *why* a model decided as it did. The FFNN has no per-word weights, so its column shows only the prediction, which is a direct, visible example of the interpretability trade-off discussed in Section 3. If the models disagree, the app displays a warning that mixed or sarcastic reviews are where our models struggle most. A final panel shows the cleaned text the models actually received.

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

We validated the application in three ways. First, we checked that the predictions the app shows match the saved models: running the same cleaned text through each pipeline outside Streamlit gives the same probabilities, for example the 98.2% / 63.9% / 81.7% negative confidences on the *Mixed* example. Second, we ran the app headlessly with Streamlit's `AppTest` to confirm that all three models load, that the shared `preprocess()` function is active, and that a review produces a prediction from every model without errors. Third, we checked the four example buttons, empty input and model disagreement by hand in the deployed app. <!-- TODO Baowen: confirm on the live URL after the app fix is pushed --> During this final check we found and fixed a regression. After the cleaning code moved into `scripts/preprocessing.py`, the app's old import of the cleaning script failed silently, so the app fell back to basic HTML/whitespace cleaning. The app now imports `preprocess()` directly, and the sidebar displays which cleaning function is active, so this kind of mismatch would be visible immediately.

One limitation remains. The saved vectorizers use scikit-learn's default token pattern, which splits "don't" into "don" and drops the "t". Some negation information is therefore lost at tokenization even though preprocessing standardizes contractions. Retraining with the contraction-preserving `TOKEN_PATTERN` defined in `scripts/preprocessing.py` is listed as future work in Section 6.

A new maintainer can run the app with `pip install -r requirements.txt` followed by `streamlit run app.py` (it opens at `http://localhost:8501`). To reproduce the results from scratch, they download the Kaggle CSV into `data/`, run `scripts/clean_reviews_script_final.py` to rebuild the seed-44 sample, cleaned text and shared splits, rerun the notebooks to retrain the models, and run `python scripts/export_metrics.py` to refresh the metrics shown in the app. Adding a new model requires saving it to `models/` and adding one line to the `MODELS` dictionary in `app.py`. The full commands are listed in Appendix A.

## 5. Individual Contributions

*Target: 0.5–1 page*

**Baowen Liu — App Engineer.** [Describe specific completed application functionality, model integration, deployment, testing and report contributions. Identify concrete deliverables.]

**Henry Benner — ML Engineer (classical).** [Describe specific completed classical model development, feature engineering, evaluation and report contributions. Identify concrete deliverables.]

**Tarun Shivakumar — Data Engineer and Analyst / Writer.** [Describe specific completed data engineering, reproducibility, analysis and report contributions. Identify concrete deliverables.]

**Andrew Kobasko — Project Lead and ML Engineer (deep).** [Describe specific completed preprocessing, FFNN development, experimentation, evaluation, coordination and report contributions. Identify concrete deliverables.]

<!-- Confirm roles and completed work with each member. Use one short paragraph per member, covering the entire project rather than only the last milestone. -->

## 6. Lessons Learned and Future Work

*Target: 0.5–1 page*

### 6.1 Project retrospective

[Explain what surprised the team about real-world review data, including data quality, ambiguous sentiment, class imbalance or the competitiveness of simpler models, as supported by actual observations. Discuss which technical decisions worked well and which would be changed if the project restarted. Connect each lesson to a concrete result or experience.]

### 6.2 Recommended next steps

[Identify the most valuable improvements with additional time. Explain how each would address a documented limitation, how it could be evaluated, and why it was not included in the final scope. Potential directions include contextual text representations, improved minority-class detection, independent domain validation or better application monitoring. Prioritize based on actual findings.]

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
