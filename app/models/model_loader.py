import pickle 
# pickle is used to download and load the dataset
with open ("logistic_regression_model.pkl", "rb") as f:
    model = pickle.load(f)

with open ("count_vectorizer.pkl","rb") as f:
    vectorizer = pickle.load(f)