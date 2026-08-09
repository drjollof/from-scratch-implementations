import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from preprocessing import load_and_preprocess_data
from logistic_regression import LogisticRegressionFromScratch

def run_benchmark():
    print("Loading and preprocessing data...")
    data_path = 'data/cdc_diabetes_health_indicators.csv'
    X_train, X_test, y_train, y_test = load_and_preprocess_data(data_path)
    
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    
    # From-Scratch Implementation
    print("\n--- Training From-Scratch Model ---")
    scratch_model = LogisticRegressionFromScratch(learning_rate=0.1, n_iterations=2000)
    
    start_time = time.time()
    scratch_model.fit(X_train, y_train)
    scratch_time = time.time() - start_time
    
    scratch_preds = scratch_model.predict(X_test)
    scratch_acc = accuracy_score(y_test, scratch_preds)
    scratch_f1 = f1_score(y_test, scratch_preds)
    
    print(f"Time: {scratch_time:.4f}s")
    print(f"Accuracy: {scratch_acc:.4f}")
    print(f"F1 Score: {scratch_f1:.4f}")
    
    # scikit-learn Implementation
    print("\n--- Training scikit-learn Model ---")
    sklearn_model = LogisticRegression(penalty=None, solver='lbfgs', max_iter=2000)
    
    start_time = time.time()
    sklearn_model.fit(X_train, y_train)
    sklearn_time = time.time() - start_time
    
    sklearn_preds = sklearn_model.predict(X_test)
    sklearn_acc = accuracy_score(y_test, sklearn_preds)
    sklearn_f1 = f1_score(y_test, sklearn_preds)
    
    print(f"Time: {sklearn_time:.4f}s")
    print(f"Accuracy: {sklearn_acc:.4f}")
    print(f"F1 Score: {sklearn_f1:.4f}")
    
    print("\n--- Weight Comparison ---")
    
    df_raw = pd.read_csv(data_path)
    feature_names = df_raw.drop(columns=['Diabetes_binary']).columns.tolist()
    
    weights_df = pd.DataFrame({
        'Feature': feature_names,
        'From_Scratch': scratch_model.weights,
        'scikit_learn': sklearn_model.coef_[0]
    })
    
    weights_df['Abs_Diff'] = np.abs(weights_df['From_Scratch'] - weights_df['scikit_learn'])
    
    print(weights_df.sort_values(by='Abs_Diff', ascending=False).to_string(index=False))
    
    print("\nBias Comparison:")
    print(f"From-Scratch Bias: {scratch_model.bias:.4f}")
    print(f"scikit-learn Intercept: {sklearn_model.intercept_[0]:.4f}")

if __name__ == '__main__':
    run_benchmark()
