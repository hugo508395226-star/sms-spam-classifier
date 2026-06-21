import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import learning_curve
from config import PLOTS_DIR, CV_FOLDS, SCORING


def configure_font():
    from config import CN_FONT_CANDIDATES
    for font_path in CN_FONT_CANDIDATES:
        if os.path.exists(font_path):
            from matplotlib import font_manager
            font_manager.fontManager.addfont(font_path)
            prop = font_manager.FontProperties(fname=font_path)
            font_name = prop.get_name()
            matplotlib.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
            matplotlib.rcParams['axes.unicode_minus'] = False
            return font_name
    matplotlib.rcParams['axes.unicode_minus'] = False
    return None


def plot_grid_heatmap(c_records, output_dir=None):
    if output_dir is None:
        output_dir = PLOTS_DIR
    os.makedirs(output_dir, exist_ok=True)
    configure_font()

    cw_map = {None: 'None', 'balanced': 'balanced'}
    c_vals = sorted(set(r[0] for r in c_records))
    cw_vals = sorted(set(cw_map[r[1]] for r in c_records), reverse=True)

    score_matrix = np.zeros((len(cw_vals), len(c_vals)))
    for C, cw, score in c_records:
        ci = c_vals.index(C)
        ri = cw_vals.index(cw_map[cw])
        score_matrix[ri, ci] = score

    plt.figure(figsize=(8, 5))
    sns.heatmap(score_matrix, annot=True, fmt='.4f', cmap='YlOrRd',
                xticklabels=[str(c) for c in c_vals],
                yticklabels=[str(c) for c in cw_vals])
    plt.title('LinearSVC 超参数搜索热力图 (F1 Macro)')
    plt.xlabel('C (正则化强度)')
    plt.ylabel('class_weight')
    path = os.path.join(output_dir, 'grid_heatmap.png')
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"热力图已保存: {path}")
    return path


def plot_learning_curve(model, X, y, output_dir=None):
    if output_dir is None:
        output_dir = PLOTS_DIR
    os.makedirs(output_dir, exist_ok=True)
    configure_font()

    train_sizes = np.linspace(0.1, 1.0, 10)
    train_sizes_abs, train_scores, test_scores = learning_curve(
        model, X, y, train_sizes=train_sizes, cv=CV_FOLDS,
        scoring=SCORING, n_jobs=-1, random_state=42
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    test_mean = test_scores.mean(axis=1)
    test_std = test_scores.std(axis=1)

    plt.figure(figsize=(8, 5))
    plt.fill_between(train_sizes_abs, train_mean - train_std,
                     train_mean + train_std, alpha=0.2, color='#3498db')
    plt.fill_between(train_sizes_abs, test_mean - test_std,
                     test_mean + test_std, alpha=0.2, color='#e74c3c')
    plt.plot(train_sizes_abs, train_mean, 'o-', color='#3498db',
             label=f'训练集 (CV={CV_FOLDS})')
    plt.plot(train_sizes_abs, test_mean, 's-', color='#e74c3c',
             label=f'验证集 (CV={CV_FOLDS})')
    plt.xlabel('训练样本数')
    plt.ylabel('F1 Macro')
    plt.title('学习曲线')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    path = os.path.join(output_dir, 'learning_curve.png')
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"学习曲线已保存: {path}")
    return path


def plot_nb_alpha_curve(alpha_scores, output_dir=None):
    if output_dir is None:
        output_dir = PLOTS_DIR
    os.makedirs(output_dir, exist_ok=True)
    configure_font()

    alphas = [a for a, _ in alpha_scores]
    scores = [s for _, s in alpha_scores]

    plt.figure(figsize=(7, 4))
    plt.plot(alphas, scores, 'o-', color='#2ecc71', markersize=8)
    plt.xlabel('alpha (平滑参数)')
    plt.ylabel('F1 Macro')
    plt.title('MultinomialNB alpha 参数搜索')
    plt.xscale('log')
    plt.grid(True, alpha=0.3)
    for a, s in zip(alphas, scores):
        plt.annotate(f'{s:.4f}', (a, s), textcoords="offset points",
                     xytext=(0, 10), ha='center', fontsize=9)
    path = os.path.join(output_dir, 'nb_alpha_curve.png')
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"NB参数曲线已保存: {path}")
    return path


def get_grid_heatmap_data(c_records):
    cw_map = {None: 'None', 'balanced': 'balanced'}
    c_vals = sorted(set(r[0] for r in c_records))
    cw_vals = sorted(set(cw_map[r[1]] for r in c_records), reverse=True)
    data = []
    for C, cw, score in c_records:
        ci = c_vals.index(C)
        ri = cw_vals.index(cw_map[cw])
        data.append([ci, ri, round(float(score), 4)])
    scores_list = [s for _, _, s in c_records]
    return {
        'c_vals': [str(c) for c in c_vals],
        'cw_vals': cw_vals,
        'data': data,
        'min': round(float(min(scores_list)), 4),
        'max': round(float(max(scores_list)), 4),
    }


def get_learning_curve_data(model, X, y):
    train_sizes = np.linspace(0.1, 1.0, 10)
    train_sizes_abs, train_scores, test_scores = learning_curve(
        model, X, y, train_sizes=train_sizes, cv=CV_FOLDS,
        scoring=SCORING, n_jobs=-1, random_state=42
    )
    return {
        'train': [[int(n), round(float(s), 4)] for n, s in zip(train_sizes_abs, train_scores.mean(axis=1))],
        'test': [[int(n), round(float(s), 4)] for n, s in zip(train_sizes_abs, test_scores.mean(axis=1))],
    }


def get_nb_alpha_data(alpha_scores):
    return {
        'alphas': [str(a) for a, _ in alpha_scores],
        'scores': [round(float(s), 4) for _, s in alpha_scores],
    }
