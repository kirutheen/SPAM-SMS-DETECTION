

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

data = pd.read_csv("spam.csv", encoding="latin-1")
data.columns = data.columns.str.strip()

data = data[['v1', 'v2']]

data.rename(columns={'v1': 'label', 'v2': 'message'}, inplace=True)

data['label'] = data['label'].map({'spam': 1, 'ham': 0})

X = data['message']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y6
)

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Support Vector Machine": LinearSVC()
}
for name, model in models.items():
    print("\n" + "="*45)
    print(f"MODEL: {name}")
    print("="*45)

    clf = Pipeline(steps=[
        ("tfidf", TfidfVectorizer(
            stop_words='english',
            lowercase=True,
            max_df=0.95,
            min_df=2
        )),
        ("model", model)
    ])

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

sample_sms = ["Congratulations! You have won a free mobile recharge. Click now"]

prediction = clf.predict(sample_sms)[0]

print("\nSample SMS:", sample_sms[0])
print("Prediction (1 = Spam, 0 = Ham):", prediction)