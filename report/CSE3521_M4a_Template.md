# Amazon Review Sentiment Classification

**Final Project Report | Project Closeout · Milestone 4a**  
**CSE 3521: Survey of AI · Autumn 2026 · Group Gamma**  
**The Ohio State University · Data seed: 44 · Submission: [Date]**  
**GitHub repository:** https://github.com/PowerSixxx/cse3521-sentiment  
**Live application:** [Insert live Streamlit URL]  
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

[Describe the deployed Streamlit application, its intended users, supported inputs, available models and outputs. Identify the actual application entry point, preprocessing components, serialized vectorizers and trained model artifacts. Explain how the inference pipeline reproduces training-time transformations.]

![Final application architecture: input, preprocessing, feature transformation, model inference and output.](figures/m4_system_architecture.png){width=85%}

### 4.2 User experience

![Deployed Streamlit interface showing an example prediction.](figures/m4_app_interface.png){width=80%}

[Walk through a representative user interaction from review submission to displayed prediction. Explain any model selection, confidence scores or comparison features actually available. Do not describe unimplemented features as delivered.]

### 4.3 Deployment and handover

| Deliverable | Location / status |
|---|---|
| Live application | [Insert verified live URL] |
| Source repository | https://github.com/PowerSixxx/cse3521-sentiment |
| Final release / commit | [Insert] |
| Reproduction instructions | [README path] |
| Model artifacts | [Path or retrieval instructions] |
| Known operational limitations | [Insert] |

[Describe the verified deployment environment, basic validation performed, and any unresolved issues. Explain how a new maintainer can reproduce results or run the application. Place detailed commands in Appendix A.]

## 5. Individual Contributions

*Target: 0.5–1 page*

**Baowen Liu — App Engineer.** [Describe specific completed application functionality, model integration, deployment, testing and report contributions. Identify concrete deliverables.]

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
