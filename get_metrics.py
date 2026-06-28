import pickle
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

try:
    with open('final_model/model.pkl', 'rb') as f:
        model = pickle.load(f)

    train_data = np.load('Artifacts/09_16_2024_20_41_32/data_transformation/transformed/train.npy')
    x_train = train_data[:, :-1]
    y_train = train_data[:, -1]

    test_data = np.load('Artifacts/09_16_2024_20_41_32/data_transformation/transformed/test.npy')
    x_test = test_data[:, :-1]
    y_test = test_data[:, -1]

    print(f"Model Type: {type(model).__name__}")
    
    print("\n--- Training Data Metrics ---")
    y_train_pred = model.predict(x_train)
    print(f"Accuracy:  {accuracy_score(y_train, y_train_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_train, y_train_pred):.4f}")
    print(f"Precision: {precision_score(y_train, y_train_pred):.4f}")
    print(f"Recall:    {recall_score(y_train, y_train_pred):.4f}")

    print("\n--- Testing Data Metrics ---")
    y_test_pred = model.predict(x_test)
    print(f"Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_test, y_test_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_test_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_test_pred):.4f}")
except Exception as e:
    print(f"Error: {e}")
