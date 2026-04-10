import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    Computes key performance metrics and prints them.
    """
    acc = accuracy_score(y_true, y_pred)
    # The dataset has binary classes 'Normal' and 'Attack'. Here we map 'Attack' to the positive class.
    # Note: scikit-learn precision_score needs string pos_label if targets are strings.
    pos_label = 'Attack'
    
    # Try/except block in case target distribution or labels vary
    try:
        prec = precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
        rec = recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
        f1 = f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    except Exception as e:
        print(f"Warning mapping pos_label {pos_label}: {e}")
        prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    print(f"--- {model_name} Evaluation ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("----------------------------\n")
    
    return acc, prec, rec, f1

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    """
    Generates and returns a confusion matrix plot.
    """
    cm = confusion_matrix(y_true, y_pred, labels=['Normal', 'Attack'])
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'])
    ax.set_title(title)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.close(fig) # Prevent automatic display if in a script
    return fig
