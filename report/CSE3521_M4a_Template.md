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
