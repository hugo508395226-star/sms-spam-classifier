import os
import re
import sys
import uuid
import csv
import json
import threading

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from flask import (
    Flask, render_template, request, flash, redirect,
    url_for, send_file, jsonify, session
)

from config import MODEL_DIR, UPLOAD_DIR, DATA_DIR, STATIC_DIR, PLOTS_DIR

app = Flask(__name__)
app.secret_key = 'sms-spam-classifier-secret-2026'

_models = {'vectorizer': None, 'model_nb': None, 'model_svc': None}
_train_status = {'running': False, 'message': ''}
_lock = threading.Lock()

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def _load_models():
    import joblib
    for key in ['vectorizer', 'model_nb', 'model_svc']:
        path = os.path.join(MODEL_DIR, f'{key}.joblib')
        if os.path.exists(path):
            _models[key] = joblib.load(path)
            print(f"已加载: {key}")
        else:
            _models[key] = None
            print(f"未找到: {key}")


def _ensure_models():
    if _models['vectorizer'] is not None and _models['model_svc'] is not None:
        return

    if _train_status['running']:
        return

    with _lock:
        if _train_status['running']:
            return
        _train_status['running'] = True

    try:
        _train_status['message'] = '正在准备数据集...'
        from src.dataset import build_bilingual_dataset
        build_bilingual_dataset()

        _train_status['message'] = '正在训练模型...'
        from src.features import load_and_split, fit_vectorizer
        from src.train import train_all

        X_train_raw, X_test_raw, y_train, y_test = load_and_split()
        vec, X_train = fit_vectorizer(X_train_raw)
        train_all(vec, X_train, y_train)

        _load_models()
        _train_status['message'] = '训练完成'
    finally:
        with _lock:
            _train_status['running'] = False


def _get_model(choice='svc'):
    key = 'model_svc' if choice == 'svc' else 'model_nb'
    return _models[key], _models['vectorizer']


def _highlight_keywords(text, keywords):
    if not keywords:
        return text
    sorted_kw = sorted(keywords, key=lambda x: -len(x))
    escaped = text
    for kw in sorted_kw:
        kw_clean = re.escape(kw)
        escaped = re.sub(
            rf'({kw_clean})',
            r'<span class="keyword-highlight">\1</span>',
            escaped,
            flags=re.IGNORECASE
        )
    return escaped


@app.route('/')
def index():
    data = session.pop('classify_result', None)
    if data:
        return render_template('index.html', **data)
    return render_template('index.html', text='', result=None)


@app.route('/classify', methods=['POST'])
def classify():
    text = request.form.get('text', '').strip()
    model_choice = request.form.get('model_choice', 'svc')
    compare = request.form.get('compare') == '1'

    if not _models['vectorizer']:
        _ensure_models()
        if not _models['vectorizer']:
            flash('模型尚未训练完成，请稍后再试', 'warning')
            return redirect(url_for('index'))

    model, vec = _get_model(model_choice)
    if model is None:
        flash('所选模型不可用', 'error')
        return redirect(url_for('index'))

    from src.predict import predict_single
    result = predict_single(text, vec, model)
    result_compare = None
    models_agree = None
    other_choice = None

    if compare:
        other_choice = 'nb' if model_choice == 'svc' else 'svc'
        other_model, _ = _get_model(other_choice)
        if other_model is not None:
            result_compare = predict_single(text, vec, other_model)
            models_agree = (result.get('prediction') == result_compare.get('prediction'))

    kw_words = [kw['word'] for kw in result.get('top_keywords', [])]
    highlighted = _highlight_keywords(text, kw_words) if text else text

    kw_words_compare = []
    highlighted_compare = ''
    if result_compare:
        kw_words_compare = [kw['word'] for kw in result_compare.get('top_keywords', [])]
        highlighted_compare = _highlight_keywords(text, kw_words_compare) if text else text

    model_label = {'svc': 'LinearSVC', 'nb': 'MultinomialNB'}

    session['classify_result'] = {
        'text': text, 'result': result,
        'highlighted_text': highlighted, 'model_choice': model_choice,
        'result_compare': result_compare, 'models_agree': models_agree,
        'model_label': model_label, 'other_choice': other_choice,
        'compare': compare, 'kw_words_compare': kw_words_compare,
        'highlighted_compare': highlighted_compare,
    }
    return redirect(url_for('index'))


@app.route('/batch', methods=['GET', 'POST'])
def batch():
    if request.method == 'GET':
        job_id = session.pop('batch_job_id', None)
        if job_id:
            data_path = os.path.join(UPLOAD_DIR, f'{job_id}_data.json')
            if os.path.exists(data_path):
                with open(data_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                return render_template('batch.html', **data)
        return render_template('batch.html', results=None)

    file = request.files.get('file')
    if not file or not file.filename.endswith('.csv'):
        flash('请上传 CSV 文件', 'error')
        return redirect(url_for('batch'))

    model_choice = request.form.get('model_choice', 'svc')
    compare = request.form.get('compare') == '1'

    if not _models['vectorizer']:
        _ensure_models()
        if not _models['vectorizer']:
            flash('模型尚未训练完成', 'warning')
            return redirect(url_for('batch'))

    model, vec = _get_model(model_choice)
    if model is None:
        flash('所选模型不可用', 'error')
        return redirect(url_for('batch'))

    job_id = uuid.uuid4().hex[:12]
    upload_path = os.path.join(UPLOAD_DIR, f'{job_id}.csv')

    try:
        file.save(upload_path)
    except Exception as e:
        flash(f'文件保存失败: {e}', 'error')
        return redirect(url_for('batch'))

    from src.predict import predict_batch
    results, detected_col, total = predict_batch(upload_path, vec, model)

    agree_count = 0
    if compare:
        other_choice = 'nb' if model_choice == 'svc' else 'svc'
        other_model, _ = _get_model(other_choice)
        if other_model is not None:
            results_compare, _, _ = predict_batch(upload_path, vec, other_model)
            for i, r in enumerate(results):
                rc = results_compare[i]
                r['pred_other'] = rc['prediction']
                r['conf_other'] = rc['confidence']
                r['agree'] = (r['prediction'] == rc['prediction'])
                if r['agree']:
                    agree_count += 1

    result_path = os.path.join(UPLOAD_DIR, f'{job_id}_result.csv')
    with open(result_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        if compare:
            writer.writerow(['序号', '文本', '主模型结果', '主模型置信度',
                             '对比模型结果', '对比模型置信度', '是否一致'])
            for r in results:
                writer.writerow([r['index'] + 1, r['text'], r['prediction'],
                                 f"{r['confidence']:.2%}",
                                 r.get('pred_other', ''), f"{r.get('conf_other', 0):.2%}",
                                 '一致' if r.get('agree') else '不一致'])
        else:
            writer.writerow(['序号', '文本', '分类结果', '置信度'])
            for r in results:
                writer.writerow([r['index'] + 1, r['text'], r['prediction'],
                                 f"{r['confidence']:.2%}"])

    data_path = os.path.join(UPLOAD_DIR, f'{job_id}_data.json')
    model_label = {'svc': 'LinearSVC', 'nb': 'MultinomialNB'}
    primary_model_name = model_label.get(model_choice, model_choice)

    template_data = {
        'results': results, 'total': total,
        'detected_col': detected_col, 'job_id': job_id,
        'compare': compare,
        'model_choice': model_choice,
        'primary_model_name': primary_model_name,
    }
    if compare:
        other_model_name = model_label.get(other_choice, other_choice)
        template_data['results_compare'] = True
        template_data['agree_count'] = agree_count
        template_data['other_model_name'] = other_model_name
    with open(data_path, 'w', encoding='utf-8') as f:
        json.dump(template_data, f, ensure_ascii=False, default=str)

    session['batch_job_id'] = job_id
    return redirect(url_for('batch'))


@app.route('/batch/download/<job_id>')
def batch_download(job_id):
    result_path = os.path.join(UPLOAD_DIR, f'{job_id}_result.csv')
    if not os.path.exists(result_path):
        flash('文件不存在', 'error')
        return redirect(url_for('batch'))
    return send_file(result_path, as_attachment=True,
                     download_name='分类结果.csv', mimetype='text/csv')


@app.route('/evaluate', methods=['GET', 'POST'])
def evaluate():
    EVAL_CACHE = os.path.join(UPLOAD_DIR, '_eval_cache.json')

    if request.method == 'POST':
        try:
            _ensure_models()
            if not _models['vectorizer']:
                flash('模型尚未训练，无法评估', 'warning')
                return redirect(url_for('evaluate'))

            from src.features import load_and_split, fit_vectorizer
            from src.evaluate import evaluate_models

            X_train_raw, X_test_raw, y_train, y_test = load_and_split()
            vec = _models['vectorizer']
            from src.preprocessing import preprocess_for_tfidf
            X_test = vec.transform(preprocess_for_tfidf(X_test_raw))

            models_dict = {k.replace('model_', '').upper(): v
                           for k, v in _models.items()
                           if k.startswith('model_') and v is not None}
            eval_data = evaluate_models(models_dict, X_test, y_test, vec,
                                          X_test_texts=X_test_raw)

            train_viz_data = {}
            from src.training_viz import get_grid_heatmap_data, get_learning_curve_data, get_nb_alpha_data
            import glob as _glob
            try:
                record_files = list(_glob.glob(os.path.join(MODEL_DIR, '*_grid_records.json')))
                if record_files:
                    with open(record_files[0], 'r') as f:
                        records = json.load(f)
                    train_viz_data['grid_heatmap'] = get_grid_heatmap_data(records)
            except Exception:
                pass
            try:
                if _models['model_svc'] is not None:
                    from src.features import load_and_split, fit_vectorizer
                    X_train_raw, _, y_train, _ = load_and_split()
                    vec2 = _models['vectorizer']
                    from src.preprocessing import preprocess_for_tfidf
                    X_train_proc = vec2.transform(preprocess_for_tfidf(X_train_raw))
                    train_viz_data['learning_curve'] = get_learning_curve_data(
                        _models['model_svc'], X_train_proc, y_train)
            except Exception:
                pass
            try:
                nb_record_files = list(_glob.glob(os.path.join(MODEL_DIR, '*_nb_alpha_records.json')))
                if nb_record_files:
                    with open(nb_record_files[0], 'r') as f:
                        alpha_records = json.load(f)
                    train_viz_data['nb_alpha'] = get_nb_alpha_data(alpha_records)
            except Exception:
                pass

            try:
                cache = {'eval_data': eval_data, 'train_viz_data': train_viz_data}
                with open(EVAL_CACHE, 'w', encoding='utf-8') as _f:
                    json.dump(cache, _f, ensure_ascii=False, default=str)
            except Exception:
                pass
            return render_template('evaluate.html', eval_data=eval_data,
                                   train_viz_data=train_viz_data)
        except Exception as e:
            flash(f'评估出错: {e}', 'error')
            return redirect(url_for('evaluate'))

    eval_data = None
    train_viz_data = {}
    if os.path.exists(EVAL_CACHE):
        try:
            with open(EVAL_CACHE, 'r', encoding='utf-8') as f:
                cache = json.load(f)
            eval_data = cache.get('eval_data')
            train_viz_data = cache.get('train_viz_data', {})
        except Exception:
            pass
    return render_template('evaluate.html', eval_data=eval_data,
                           train_viz_data=train_viz_data)


@app.route('/train', methods=['POST'])
def train():
    try:
        for key in list(_models.keys()):
            _models[key] = None
        _ensure_models()
        flash('模型训练完成！', 'success')
    except Exception as e:
        flash(f'训练失败: {e}', 'error')
    return redirect(url_for('index'))


@app.route('/stats')
def stats():
    try:
        from src.stats import generate_stats
        force = request.args.get('refresh') == '1'
        stats_data = generate_stats(force=force)
    except Exception as e:
        flash(f'生成统计数据时出错: {e}', 'error')
        return redirect(url_for('index'))
    chart_data = stats_data.pop('chart_data', {})
    return render_template('stats.html', stats=stats_data, chart_data=chart_data)


@app.errorhandler(404)
def not_found(e):
    return render_template('index.html', text='', result=None), 404


@app.errorhandler(500)
def server_error(e):
    flash('服务器内部错误，请重试', 'error')
    return redirect(url_for('index'))


print("=" * 50)
print("  短信智检 - SMS Spam Classifier")
print("=" * 50)

_load_models()

if _models['vectorizer'] is None:
    print("模型未找到，首次请求时将自动训练...")
else:
    print("模型已就绪")

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
