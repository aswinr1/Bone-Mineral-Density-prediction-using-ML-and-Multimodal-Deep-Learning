import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import gradio as gr

def load_data():
    df = pd.read_csv("bmd.csv")
    df['fracture'] = (df['fracture'] == 'fracture').astype(int)
    df['sex'] = (df['sex'] == 'F').astype(int)
    df['medication'] = df['medication'].astype('category').cat.codes
    features = ['age', 'weight_kg', 'height_cm', 'waiting_time', 'bmd', 'sex', 'medication']
    X = df[features].values
    y = df['fracture'].values
    return X, y

def evaluate_models():
    X, y = load_data()
    results = {}

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    y_rf = rf.predict(X)
    results['Random Forest'] = {
        "accuracy": accuracy_score(y, y_rf),
        "precision": precision_score(y, y_rf),
        "recall": recall_score(y, y_rf),
        "f1": f1_score(y, y_rf)
    }

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X, y)
    y_lr = lr.predict(X)
    results['Logistic Regression'] = {
        "accuracy": accuracy_score(y, y_lr),
        "precision": precision_score(y, y_lr),
        "recall": recall_score(y, y_lr),
        "f1": f1_score(y, y_lr)
    }

    # KNN
    knn = KNeighborsClassifier(n_neighbors=25)
    knn.fit(X, y)
    y_knn = knn.predict(X)
    results['KNN'] = {
        "accuracy": accuracy_score(y, y_knn),
        "precision": precision_score(y, y_knn),
        "recall": recall_score(y, y_knn),
        "f1": f1_score(y, y_knn)
    }

    # Create DataFrame for table
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    table = pd.DataFrame({model: [results[model][m] for m in metrics] for model in results}, index=metrics).T.round(3)

    # Pie chart for accuracy
    fig1, ax1 = plt.subplots()
    accs = [results[m]['accuracy'] for m in results]
    ax1.pie(accs, labels=list(results.keys()), autopct='%1.1f%%', startangle=140)
    ax1.set_title('Model Accuracy Comparison')

    # Bar chart for precision, recall, f1
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    bar_width = 0.2
    models = list(results.keys())
    x = np.arange(len(models))
    for idx, metric in enumerate(['precision', 'recall', 'f1']):
        values = [results[m][metric] for m in models]
        ax2.bar(x + idx*bar_width, values, width=bar_width, label=metric.capitalize())
    ax2.set_xticks(x + bar_width)
    ax2.set_xticklabels(models)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Score")
    ax2.set_title("Precision, Recall, F1-score Comparison")
    ax2.legend()
    plt.tight_layout()

    return fig1, fig2, table

with gr.Blocks() as demo:
    gr.Markdown("# Model Performance Dashboard")
    gr.Markdown("This dashboard compares Random Forest, Logistic Regression, and KNN on the BMD dataset using accuracy (pie chart), precision/recall/F1-score (bar chart), and a summary table.")
    btn = gr.Button("Show Model Performance")
    pie_output = gr.Plot(label="Accuracy Pie Chart")
    bar_output = gr.Plot(label="Precision/Recall/F1 Bar Chart")
    table_output = gr.Dataframe(label="Performance Table")
    btn.click(evaluate_models, inputs=[], outputs=[pie_output, bar_output, table_output])

demo.launch()
