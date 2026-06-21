import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from config import PLOTS_DIR, CN_FONT_CANDIDATES


def configure_chinese_font():
    for font_path in CN_FONT_CANDIDATES:
        if os.path.exists(font_path):
            from matplotlib import font_manager
            font_manager.fontManager.addfont(font_path)
            prop = font_manager.FontProperties(fname=font_path)
            font_name = prop.get_name()
            matplotlib.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
            matplotlib.rcParams['axes.unicode_minus'] = False
            print(f"中文字体: {font_name}")
            return font_name
    matplotlib.rcParams['axes.unicode_minus'] = False
    print("未找到中文字体，使用默认")
    return None


def plot_confusion_matrix(y_true, y_pred, name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['正常', '垃圾'], yticklabels=['正常', '垃圾'])
    plt.title(f'{name} 混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    path = os.path.join(PLOTS_DIR, f'confusion_{name}.png')
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    return cm


def plot_roc_curves(models_dict, X_test, y_test):
    plt.figure(figsize=(7, 6))
    for name, model in models_dict.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC={roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='随机 (AUC=0.500)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假阳率 (FPR)')
    plt.ylabel('真阳率 (TPR)')
    plt.title('ROC 曲线对比')
    plt.legend(loc='lower right')
    path = os.path.join(PLOTS_DIR, 'roc_curve.png')
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()


def plot_pr_curves(models_dict, X_test, y_test):
    plt.figure(figsize=(7, 6))
    for name, model in models_dict.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        plt.plot(recall, precision, lw=2, label=f'{name} (AP={ap:.3f})')
    plt.xlabel('召回率 (Recall)')
    plt.ylabel('精确率 (Precision)')
    plt.title('P-R 曲线对比')
    plt.legend(loc='lower left')
    path = os.path.join(PLOTS_DIR, 'pr_curve.png')
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()


def get_feature_importance(model, vectorizer, name):
    feature_names = vectorizer.get_feature_names_out()
    items = []

    if hasattr(model, 'feature_log_prob_'):
        log_prob = model.feature_log_prob_
        spam_weights = log_prob[1] - log_prob[0]
        top_pos = np.argsort(spam_weights)[-20:][::-1]
        top_neg = np.argsort(spam_weights)[:20]
        for idx in top_pos:
            items.append({'term': feature_names[idx], 'type': 'spam', 'weight': float(spam_weights[idx])})
        for idx in top_neg:
            items.append({'term': feature_names[idx], 'type': 'ham', 'weight': float(spam_weights[idx])})

    elif hasattr(model, 'estimator') and hasattr(model.estimator, 'coef_'):
        coef = model.estimator.coef_.toarray() if hasattr(model.estimator.coef_, 'toarray') else model.estimator.coef_
        coef = coef.flatten()
        top_pos = np.argsort(coef)[-20:][::-1]
        top_neg = np.argsort(coef)[:20]
        for idx in top_pos:
            items.append({'term': feature_names[idx], 'type': 'spam', 'weight': float(coef[idx])})
        for idx in top_neg:
            items.append({'term': feature_names[idx], 'type': 'ham', 'weight': float(coef[idx])})

    return items


def evaluate_models(models_dict, X_test, y_test, vectorizer, X_test_texts=None):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    configure_chinese_font()

    results = {}
    for name, model in models_dict.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        report = classification_report(y_test, y_pred,
                                       target_names=['正常', '垃圾'],
                                       output_dict=True)
        cm = plot_confusion_matrix(y_test, y_pred, name)
        fi = get_feature_importance(model, vectorizer, name)

        # ROC data
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        # PR data
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)

        fp_indices = np.where((y_test == 0) & (y_pred == 1))[0]
        fn_indices = np.where((y_test == 1) & (y_pred == 0))[0]

        fp_samples = []
        if X_test_texts is not None:
            for idx in fp_indices[np.argsort(-y_proba[fp_indices])][:10]:
                fp_samples.append({
                    'text': str(X_test_texts[idx])[:200],
                    'confidence': float(y_proba[idx]),
                    'true': '正常',
                    'predicted': '垃圾',
                })

        fn_samples = []
        if X_test_texts is not None:
            for idx in fn_indices[np.argsort(-(1 - y_proba[fn_indices]))][:10]:
                fn_samples.append({
                    'text': str(X_test_texts[idx])[:200],
                    'confidence': float(1 - y_proba[idx]),
                    'true': '垃圾',
                    'predicted': '正常',
                })

        results[name] = {
            'report': report,
            'confusion_matrix': cm.tolist(),
            'feature_importance': fi,
            'false_positives': fp_samples,
            'false_negatives': fn_samples,
            'fp_count': int(len(fp_indices)),
            'fn_count': int(len(fn_indices)),
            'roc': [[float(x), float(y)] for x, y in zip(fpr, tpr)],
            'auc': float(roc_auc),
            'pr': [[float(x), float(y)] for x, y in zip(recall, precision)],
            'ap': float(ap),
        }
        print(f"{name}: acc={report['accuracy']:.4f}, "
              f"f1_spam={report['垃圾']['f1-score']:.4f}, "
              f"FP={len(fp_indices)}, FN={len(fn_indices)}, AUC={roc_auc:.4f}")

    plot_roc_curves(models_dict, X_test, y_test)
    plot_pr_curves(models_dict, X_test, y_test)
    print("图表已保存到 static/eval_plots/")
    return results
