import os
import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score, GridSearchCV
from config import (
    MODEL_DIR, NB_PARAM_GRID, SVC_PARAM_GRID, CV_FOLDS, SCORING
)


def train_nb(X_train, y_train):
    grid = GridSearchCV(
        MultinomialNB(), NB_PARAM_GRID,
        cv=CV_FOLDS, scoring=SCORING, n_jobs=-1, verbose=0
    )
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    print(f"NB alpha={grid.best_params_['alpha']}, CV={grid.best_score_:.4f}")

    path = os.path.join(MODEL_DIR, 'model_nb.joblib')
    joblib.dump(best, path)

    alpha_scores = []
    for params, mean_score in zip(grid.cv_results_['params'],
                                   grid.cv_results_['mean_test_score']):
        alpha_scores.append((params['alpha'], mean_score))

    return best, grid.best_score_, alpha_scores


def train_svc(X_train, y_train):
    best_score = -1
    best_model = None
    best_params = None
    c_records = []

    param_grid = SVC_PARAM_GRID
    for C in param_grid['C']:
        for cw in param_grid['class_weight']:
            base = LinearSVC(C=C, class_weight=cw, max_iter=3000,
                             dual=True, random_state=42)
            cal = CalibratedClassifierCV(base, cv=3, method='sigmoid')
            scores = cross_val_score(cal, X_train, y_train,
                                     cv=CV_FOLDS, scoring=SCORING, n_jobs=-1)
            mean_score = scores.mean()
            c_records.append((C, cw, mean_score))
            print(f"SVC C={C}, cw={cw}: {mean_score:.4f}")
            if mean_score > best_score:
                best_score = mean_score
                best_params = {'C': C, 'class_weight': cw}

    base = LinearSVC(C=best_params['C'], class_weight=best_params['class_weight'],
                     max_iter=3000, dual=True, random_state=42)
    best_model = CalibratedClassifierCV(base, cv=3, method='sigmoid')
    best_model.fit(X_train, y_train)

    print(f"SVC params={best_params}, CV={best_score:.4f}")

    path = os.path.join(MODEL_DIR, 'model_svc.joblib')
    joblib.dump(best_model, path)
    return best_model, best_score, c_records


def train_all(vec, X_train, y_train):
    print(f"训练集: {X_train.shape[0]}条, 特征: {X_train.shape[1]}个")
    from src.training_viz import plot_grid_heatmap, plot_learning_curve, plot_nb_alpha_curve

    nb, nb_score, alpha_scores = train_nb(X_train, y_train)
    svc, svc_score, c_records = train_svc(X_train, y_train)

    print(f"NB CV: {nb_score:.4f}, SVC CV: {svc_score:.4f}")

    import json
    grid_path = os.path.join(MODEL_DIR, 'svc_grid_records.json')
    with open(grid_path, 'w') as f:
        json.dump([(float(c), str(cw), float(s)) for c, cw, s in c_records], f)
    alpha_path = os.path.join(MODEL_DIR, 'nb_alpha_records.json')
    with open(alpha_path, 'w') as f:
        json.dump([(float(a), float(s)) for a, s in alpha_scores], f)

    plot_grid_heatmap(c_records)
    plot_learning_curve(svc, X_train, y_train)
    plot_nb_alpha_curve(alpha_scores)

    return nb, svc


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.features import load_and_split, fit_vectorizer

    X_train_raw, X_test_raw, y_train, y_test = load_and_split()
    vec, X_train = fit_vectorizer(X_train_raw)
    train_all(vec, X_train, y_train)
