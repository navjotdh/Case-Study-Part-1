# Case-Study-Part-1
Comparative sentiment classification of airline customer feedback using NLP, TF-IDF, and optimized machine learning models.

## Project Overview
This research examines the application of natural language processing (NLP) and machine learning to classify airline customer feedback into positive, negative, and neutral sentiments. Three classification algorithms were developed, optimized, and evaluated to identify the most effective approach to sentiment classification.

## Required Libraries
- Pandas
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn

## How to Run the Project
1. Download the Python script from this repository.
2. Download the Tweets.csv dataset from the Kaggle link provided above.
3. Place the dataset and Python script in the same folder.
4. Open the Python script in Spyder or another Python development environment.
5. Set the working directory to the project folder.
6. Run the complete script to reproduce the analysis, visualizations, and model evaluation results.
A random state of 42 was used for the data split and cross-validation to support reproducibility.

## Dataset
The Twitter US Airline Sentiment dataset was obtained from Kaggle. The original dataset contained 14,640 customer tweets across six U.S. airlines. Following data cleaning and NLP preprocessing, 14,004 observations were retained for model development.
Dataset: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

## Methodology
- Exploratory data analysis and visualization
- Missing value and duplicate assessment
- Identification of conflicting sentiment labels
- Text cleaning and contraction expansion
- Tokenization, stop-word removal, and lemmatization
- TF-IDF feature extraction using unigrams and bigrams
- Stratified 80/20 training and testing split
- Stratified five-fold cross-validation
- Hyperparameter optimization using GridSearchCV
- Model evaluation and comparison

## Classification Models
- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (SVM)

## Results
Linear SVM achieved the highest testing accuracy of 79.72% and a macro F1-score of 72.51%.

## Key Findings
Customer service issues, flight delays, and flight cancellations were among the leading reasons for customer dissatisfaction. Linear SVM performed better at identifying negative feedback than neutral feedback, highlighting the challenges associated with interpreting ambiguous customer sentiments.

## Development Environment
Python | Spyder
