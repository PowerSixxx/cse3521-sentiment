# Classical Machine Learning: Final Report Contributions

## Section 3: Models and Results

### Classical Machine Learning Models

For this project, I worked on implementing two different classical machine learning models. I worked with Multinomial Naive Bayes and Logistic Regression to classify the Amazon food reviews as either positive or negative. Both models were trained using our Group Gamma dataset, which contained 50,000 reviews that we sampled using random seed 44.

For the Multinomial Naive Bayes model, I used Bag of Words to convert the review text into different numerical features. Doing this allowed the model to classify reviews based on the frequencies of words and phrases. On top of that, I used cross-validation to tune the model and found that the best alpha value was 0.5.

For Logistic Regression, I used TF-IDF features. This considers the importance of words within a review compared to the rest of the dataset. I also used GridSearchCV to test different regularization strengths and different class weights. The best settings were a regularization strength of C = 10 and balanced class weights.

Both models were evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

### Model Performance Comparison

A majority-class baseline was used to compare these models, which always predicts positive sentiment.

| Model | Accuracy | Macro F1-score |
| --- | ---: | ---: |
| Majority-Class Baseline | 84.00% | 0.4565 |
| Multinomial Naive Bayes | 91.77% | 0.8535 |
| Logistic Regression | 92.86% | 0.8718 |

After both models were trained, Logistic Regression achieved an accuracy of 92.86% compared to 91.77% for Naive Bayes. Logistic Regression also had a higher macro F1-score of 0.8718 compared to 0.8535 for Naive Bayes. This demonstrates how Logistic Regression performed a little bit better overall. One reason that could have caused this is that TF-IDF gives more importance to useful words, while Logistic Regression learns how strongly those features relate to positive versus negative sentiment.

The Logistic Regression model was able to correctly classify 1,127 of the 1,371 negative reviews in the test set, while Naive Bayes correctly classified 1,095. This illustrates how Logistic Regression was also just slightly better at identifying negative sentiment.

Both of these models performed well, but Logistic Regression had better accuracy and a higher F1-score based on our test results. Going off of these results, Logistic Regression was the better-performing classical model for our project.

### Error Analysis and Model Limitations

I also looked over incorrectly classified reviews to understand where the models have their weak points. Some of these reviews contained negative and positive language, which can make it difficult to identify which sentiment category they fall into.

For example, one negative review described the idea of a product as great but later explained how the reviewer didn't really like the product. Another positive review mentioned that there was a problem with the expiration date but still described the product in a positive way. These examples show how mixed opinions can make sentiment classification more difficult overall.

Another possible issue is negation. Phrases such as "not very good" contain positive words like "good," but they still have a negative sentiment. Since Naive Bayes primarily relies on the frequency of words, it can struggle with the context of these phrases involving negation.

One other limitation was the imbalance between positive and negative reviews in the dataset. Since most reviews are positive, a model could achieve high accuracy without identifying every single negative review. This is why we also used macro F1-score and negative-class recall when we compared performance.

Overall, these results show that both models learned useful relationships between the review text and sentiment. However, there is still room for improvement when handling mixed language and different negative reviews.

## Section 5: Individual Contributions

As the Classical Machine Learning Engineer, I developed and maintained `notebooks/classical_models.ipynb` for our project. I worked on implementing a majority-class baseline, Multinomial Naive Bayes using Bag of Words, and Logistic Regression using TF-IDF features. I trained and tuned both of these models using cross-validation, and I evaluated their performance using accuracy, precision, recall, F1-score, and confusion matrices. I was also able to examine incorrectly classified reviews and compare the performance of both classical models. Lastly, I stored the trained models as `.joblib` files so that they could be used for our Streamlit application.

## Section 6: Lessons Learned and Future Work

Throughout this project, I have learned how different text representations and machine learning models can affect sentiment classification. One of the big things that I noticed was that accuracy alone does not always show exactly how well a model can perform, especially when the dataset contains more positive reviews than negative reviews.

On top of this, I learned how hyperparameter tuning can help improve a model's performance. By comparing Naive Bayes and Logistic Regression, I was able to notice how different approaches can produce varying results while using the exact same dataset.

If I had more time for this, I would experiment with more feature representations and hyperparameter settings. I would also focus on trying to improve how the models handle negation and reviews containing positive and negative language together.