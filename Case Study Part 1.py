# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 07:10:21 2026

@author: navjo
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
import html
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate


df = pd.read_csv ("Tweets.csv")
print(df.head(5))
print(df.columns)
df.info()
print(df.shape)

#Checking for missing and duplicate data
print('Duplicated values in the dataset:', df.duplicated().sum())
print('Null values in each column:', df.isnull().sum())
print('Total null values in the dataset:', df.isnull().sum().sum())

# Checking for duplicated customer tweets
print(df['text'].duplicated().sum())

# Removing completely duplicated rows
# df = df.drop_duplicates() - removed
# Checking the shape after removing duplicates
print(df.shape)

# Examining sentiment label consistency among repeated tweets
sentiment_consistency = df.groupby('text')['airline_sentiment'].nunique()

print('Repeated tweets with inconsistent sentiment labels:',
      (sentiment_consistency > 1).sum())

# Displaying tweets with inconsistent sentiment labels
inconsistent_text = sentiment_consistency[sentiment_consistency > 1].index

print(df[df['text'].isin(inconsistent_text)][['text', 'airline_sentiment']].sort_values('text'))

# Removing tweets with conflicting sentiment labels
df = df[~df['text'].isin(inconsistent_text)].copy()

# Checking the dataset shape after removing conflicting tweets
print(df.shape)

# Removing remaining duplicated customer tweets
df = df.drop_duplicates(subset=['text'])

# Checking the final dataset shape
print(df.shape)

# Confirming that no duplicated customer tweets remain
print('Remaining duplicated tweets:', df['text'].duplicated().sum())

# Examining the distribution of customer sentiments
print(df['airline_sentiment'].value_counts())

# Calculating the percentage distribution of sentiments
print(df['airline_sentiment'].value_counts(normalize=True) * 100)

# Examining the distribution of customer tweets by airline
print(df['airline'].value_counts())

# Examining sentiment distribution across individual airlines
print(pd.crosstab(df['airline'], df['airline_sentiment']))

# Calculating sentiment percentages for each airline
print(pd.crosstab(df['airline'], df['airline_sentiment'],
                  normalize='index') * 100)

# Examining the distribution of customer sentiments
print(df['airline_sentiment'].value_counts())

# Calculating the percentage distribution of sentiments
print(df['airline_sentiment'].value_counts(normalize=True) * 100)

# Examining the distribution of customer tweets by airline
print(df['airline'].value_counts())

# Examining sentiment distribution across individual airlines
print(pd.crosstab(df['airline'], df['airline_sentiment']))

# Calculating sentiment percentages for each airline
print(pd.crosstab(df['airline'], df['airline_sentiment'],
                  normalize='index') * 100)

# Identifying common reasons for customer dissatisfaction
negative_feedback = df[df['airline_sentiment'] == 'negative']

print(negative_feedback['negativereason'].value_counts())

# Calculating the percentage distribution of negative reasons
print(negative_feedback['negativereason'].value_counts(normalize=True) * 100)
# Calculating the number of words in each customer tweet
df['word_count'] = df['text'].str.split().str.len()

# Comparing tweet length across sentiment categories
print(df.groupby('airline_sentiment')['word_count'].describe())

# Visualizing the distribution of customer sentiments
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x='airline_sentiment',
              order=['negative', 'neutral', 'positive'],
              hue='airline_sentiment',
              palette={'negative': 'indianred',
                       'neutral': 'goldenrod',
                       'positive': 'seagreen'},
              legend=False)

plt.title('Distribution of Customer Sentiments')
plt.xlabel('Sentiment')
plt.ylabel('Number of Tweets')
plt.tight_layout()
plt.show()

# Calculating sentiment percentages for each airline
airline_percentages = pd.crosstab(
    df['airline'], df['airline_sentiment'],
    normalize='index'
) * 100

# Sorting airlines by percentage of negative feedback
airline_percentages = airline_percentages.sort_values(
    by='negative'
)

# Visualizing sentiment distribution across airlines
airline_percentages.plot(
    kind='barh', stacked=True,
    figsize=(10, 6),
    color=['indianred', 'goldenrod', 'seagreen']
)

plt.title('Customer Sentiment Distribution Across Airlines')
plt.xlabel('Percentage of Customer Tweets')
plt.ylabel('Airline')
plt.legend(title='Sentiment', loc='lower right')
plt.tight_layout()
plt.show()


# Visualizing the major reasons for customer dissatisfaction
plt.figure(figsize=(10, 6))

negative_feedback['negativereason'].value_counts().sort_values().plot(
    kind='barh', color='steelblue'
)

plt.title('Reasons for Customer Dissatisfaction')
plt.xlabel('Number of Negative Tweets')
plt.ylabel('Reason')
plt.tight_layout()
plt.show()

# Downloading required NLTK resources
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

# Creating a function for initial text cleaning
def clean_text(text):

    # Decoding HTML entities
    text = html.unescape(text)

    # Converting text to lowercase
    text = text.lower()

    # Removing URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Removing Twitter usernames
    text = re.sub(r'@\w+', '', text)

    # Removing hashtag symbols while retaining their words
    text = text.replace('#', '')

    # Removing unnecessary whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Applying initial text cleaning
df['cleaned_text'] = df['text'].apply(clean_text)

# Comparing original and cleaned customer tweets
print(df[['text', 'cleaned_text']].head(10).to_string(index=False))

# Expanding contractions to preserve sentiment information
def expand_contractions(text):

    text = text.replace("’", "'")
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bshan't\b", "shall not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'re\b", " are", text)
    text = re.sub(r"'ve\b", " have", text)
    text = re.sub(r"'ll\b", " will", text)
    text = re.sub(r"'m\b", " am", text)

    return text

df['cleaned_text'] = df['cleaned_text'].apply(expand_contractions)

# Defining English stop words
stop_words = set(stopwords.words('english'))

# Preserving words relevant to sentiment
sentiment_words = {'no', 'not', 'never', 'nor', 'very',
                   'too', 'only', 'but', 'more', 'most'}

stop_words = stop_words - sentiment_words

# Initializing the lemmatizer
lemmatizer = WordNetLemmatizer()

# Creating the NLP preprocessing function
def preprocess_text(text):

    # Removing punctuation, numbers, and special characters
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Tokenizing the text
    tokens = word_tokenize(text)

    # Removing stop words
    tokens = [word for word in tokens if word not in stop_words]

    # Applying lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # Combining tokens into processed text
    return ' '.join(tokens)

# Applying NLP preprocessing
df['processed_text'] = df['cleaned_text'].apply(preprocess_text)

# Comparing the original and processed tweets
print(df[['text', 'processed_text']].head(10).to_string(index=False))

# Checking for empty tweets after NLP preprocessing
print('Empty processed tweets:',
      (df['processed_text'].str.strip() == '').sum())

# Checking for missing values after NLP preprocessing
print('Missing processed tweets:',
      df['processed_text'].isnull().sum())

# Checking for duplicated processed tweets
print('Duplicated processed tweets:',
      df['processed_text'].duplicated().sum())

# Checking for conflicting sentiment labels after preprocessing
processed_consistency = df.groupby('processed_text')['airline_sentiment'].nunique()

print('Processed texts with conflicting sentiment labels:',
      (processed_consistency > 1).sum())

# Removing empty processed tweets
df = df[df['processed_text'].str.strip() != ''].copy()

# Identifying processed texts with conflicting sentiment labels
processed_consistency = df.groupby('processed_text')['airline_sentiment'].nunique()

conflicting_processed = processed_consistency[
    processed_consistency > 1].index

# Removing observations with conflicting sentiment labels
df = df[~df['processed_text'].isin(conflicting_processed)].copy()

# Removing remaining duplicated processed tweets
df = df.drop_duplicates(subset=['processed_text'])

# Resetting the index
df = df.reset_index(drop=True)

# Validating the final dataset
print('Final dataset shape:', df.shape)
print('Empty processed tweets:',
      (df['processed_text'].str.strip() == '').sum())
print('Duplicated processed tweets:',
      df['processed_text'].duplicated().sum())
print('Final sentiment distribution:')
print(df['airline_sentiment'].value_counts())

# Separating independent and dependent variables
X = df['processed_text']
y = df['airline_sentiment']

# Splitting the dataset into training and testing subsets
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.20,random_state=42,stratify=y)

# Checking sentiment distribution in both subsets
print('Training sentiment distribution:')
print(y_train.value_counts(normalize=True) * 100)

print('Testing sentiment distribution:')
print(y_test.value_counts(normalize=True) * 100)

# Configuring TF-IDF for feature extraction
tfidf = TfidfVectorizer(ngram_range=(1, 2),min_df=2,max_df=0.95,sublinear_tf=True)

# Defining classification models
models = {
    'Multinomial Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Linear SVM': LinearSVC(random_state=42)}


# Configuring stratified 5-fold cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Defining evaluation metrics
scoring = {
    'accuracy': 'accuracy',
    'precision': 'precision_macro',
    'recall': 'recall_macro',
    'f1': 'f1_macro'}

# Storing baseline model performance
baseline_results = []

# Evaluating each classification model
for name, model in models.items():

    # Combining feature extraction and classification
    pipeline = Pipeline([
        ('tfidf', tfidf),
        ('classifier', model)
    ])

    # Performing cross-validation on training data
    scores = cross_validate(
        pipeline, X_train, y_train,
        cv=cv,
        scoring=scoring
    )

    # Recording average cross-validation performance
    baseline_results.append({
        'Model': name,
        'Accuracy': scores['test_accuracy'].mean(),
        'Precision': scores['test_precision'].mean(),
        'Recall': scores['test_recall'].mean(),
        'F1-score': scores['test_f1'].mean()
    })

# Comparing baseline model performance
baseline_df = pd.DataFrame(baseline_results)

print(baseline_df.round(4).to_string(index=False))

from sklearn.model_selection import GridSearchCV

# Defining hyperparameters for each classification model
param_grids = { 'Multinomial Naive Bayes': {'classifier__alpha': [0.01, 0.1, 0.5, 1.0]},
'Logistic Regression': {'classifier__C': [0.1, 1, 10],'classifier__class_weight': [None, 'balanced']},
 'Linear SVM': {'classifier__C': [0.1, 1, 10],'classifier__class_weight': [None, 'balanced']}}

# Storing optimized models and their performance
optimized_models = {}
optimization_results = []

for name, model in models.items():

    # Combining TF-IDF and classification
    pipeline = Pipeline([
        ('tfidf', tfidf),
        ('classifier', model)
    ])

    # Performing hyperparameter optimization
    grid_search = GridSearchCV(
        pipeline,
        param_grid=param_grids[name],
        cv=cv,
        scoring='f1_macro',
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    # Storing the best-performing model
    optimized_models[name] = grid_search.best_estimator_

    # Recording optimization results
    optimization_results.append({
        'Model': name,
        'Best Parameters': grid_search.best_params_,
        'Best CV F1-score': grid_search.best_score_
    })

# Displaying optimization results
optimization_df = pd.DataFrame(optimization_results)

print(optimization_df.to_string(index=False))

from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix

# Storing final model evaluation results
test_results = []

# Storing model predictions
model_predictions = {}

# Evaluating optimized models on the testing dataset
for name, model in optimized_models.items():

    # Predicting sentiments for unseen customer tweets
    y_pred = model.predict(X_test)

    # Storing predictions for further analysis
    model_predictions[name] = y_pred

    # Calculating model performance metrics
    test_results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, average='macro'),
        'Recall': recall_score(y_test, y_pred, average='macro'),
        'F1-score': f1_score(y_test, y_pred, average='macro')
    })

# Comparing final model performance
test_results_df = pd.DataFrame(test_results)

print(test_results_df.round(4).to_string(index=False))

# Defining the order of sentiment categories
labels = ['negative', 'neutral', 'positive']

# Generating confusion matrices for all three models
for name, y_pred in model_predictions.items():

    cm = confusion_matrix(y_test, y_pred, labels=labels)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title('Confusion Matrix - ' + name)
    plt.xlabel('Predicted Sentiment')
    plt.ylabel('Actual Sentiment')
    plt.tight_layout()
    plt.show()
