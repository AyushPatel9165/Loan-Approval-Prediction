import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

def train_model():
     
    data = pd.read_csv(r"C:\Data Science\Project Assignments and Project Topic list\Loan-Approval-Prediction\loan_approval_dataset.csv")
 
    data.columns = data.columns.str.strip()

    
    if 'loan_status' not in data.columns:
        
        data['loan_status'] = data['approval_status']  
    
    le_target = LabelEncoder()
    data["loan_status"] = le_target.fit_transform(data["loan_status"])  

    
    cat_cols = ["education", "self_employed"]
    for col in cat_cols:
        data[col] = data[col].fillna(data[col].mode()[0])
        data[col] = LabelEncoder().fit_transform(data[col])

  
    num_cols = ["no_of_dependents", "income_annum", "loan_amount", "loan_term", "cibil_score",
                "residential_assets_value", "commercial_assets_value"]
    for col in num_cols:
        data[col] = data[col].fillna(data[col].median())

    X = data[cat_cols + num_cols]
    y = data["loan_status"]
 
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    pipeline.fit(X, y)

    # model saved karneke used
    pickle.dump(pipeline, open("loan_model.pkl", "wb"))
    print("Model saved successfully!")

if __name__ == "__main__":
    train_model()