#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_classifier.py
Обучение и выбор лучшего текстового классификатора для вашего ASR→классификации конвейера.

Обновленная версия в соответствии с ноутбуком - включает улучшенную предобработку,
расширенный набор моделей и улучшенную оценку.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import joblib
import pandas as pd
import numpy as np
import re

from typing import Dict, List, Tuple
from dataclasses import dataclass

from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, make_scorer, classification_report, accuracy_score, confusion_matrix


# ---------------------------
# Вспомогательные структуры
# ---------------------------
@dataclass
class Candidate:
    name: str
    pipeline: Pipeline
    param_grid: Dict[str, List]


# ---------------------------
# Улучшенная загрузка и предобработка данных
# ---------------------------
def find_text_column(df):
    """Находит колонку с текстом (из ноутбука)"""
    text_columns = []
    for col in df.columns:
        if df[col].dtype == 'object':
            sample_text = df[col].dropna().iloc[0] if len(df[col].dropna()) > 0 else ""
            if isinstance(sample_text, str) and len(sample_text.split()) > 1:
                text_columns.append(col)

    # Приоритет по именам колонок
    preferred_names = ['text', 'message', 'sms', 'content', 'body', 'email']
    for name in preferred_names:
        if name in df.columns:
            return name

    return text_columns[0] if text_columns else df.columns[0]


def find_label_column(df):
    """Находит колонку с метками (из ноутбука)"""
    label_columns = []
    for col in df.columns:
        unique_vals = df[col].dropna().unique()
        if len(unique_vals) <= 10:
            str_vals = [str(val).lower() for val in unique_vals]
            if any('spam' in val or 'ham' in val for val in str_vals):
                label_columns.append(col)

    preferred_names = ['label', 'class', 'category', 'type', 'spam', 'spam/ham']
    for name in preferred_names:
        if name in df.columns:
            return name

    return label_columns[0] if label_columns else None


def load_dataset(path: "enron_spam_data.csv"):
    """
    Улучшенная загрузка данных с автоматическим определением колонок
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден файл данных: {path}")

    # Пробуем разные кодировки
    last_err = None
    for enc in ("utf-8", "utf-8-sig", "cp1251", "latin-1", "windows-1251"):
        try:
            # Пробуем разные разделители
            try:
                df = pd.read_csv(path, encoding=enc)
            except:
                df = pd.read_csv(path, encoding=enc, sep='\t')
            break
        except Exception as e:
            last_err = e
    else:
        raise RuntimeError(f"Не удалось прочитать CSV {path}: {last_err}")

    print(f"📊 Загружен датасет размером: {df.shape}")
    print(f"🔍 Колонки: {list(df.columns)}")

    # Автоматическое определение колонок
    text_col = find_text_column(df)
    label_col = find_label_column(df)

    if not text_col:
        raise ValueError(f"Не найдена колонка с текстом. Доступны: {list(df.columns)}")
    
    if not label_col:
        print("⚠️ Колонка с метками не найдена. Создаем синтетические метки...")
        # Создаем синтетические метки на основе ключевых слов (из ноутбука)
        def detect_spam(text):
            if pd.isna(text):
                return 0
            text_str = str(text).lower()
            spam_keywords = ['free', 'win', 'prize', 'cash', 'claim', 'urgent', 
                           'congratulations', 'selected', 'buy now', 'click here']
            return 1 if any(keyword in text_str for keyword in spam_keywords) else 0

        df['label'] = df[text_col].apply(detect_spam)
        label_col = 'label'

    # Создаем чистый датасет
    df_clean = df[[text_col, label_col]].copy()
    df_clean.columns = ['text', 'label']

    # Преобразование меток (из ноутбука)
    df_clean['label'] = df_clean['label'].apply(
        lambda x: 1 if str(x).lower() in ['spam', '1', 'true', 'yes', 'spam']
        else 0 if str(x).lower() in ['ham', '0', 'false', 'no', 'ham']
        else x
    )

    # Конвертируем в числовой формат
    df_clean['label'] = pd.to_numeric(df_clean['label'], errors='coerce')

    # Очистка данных
    df_clean = df_clean.dropna()
    df_clean = df_clean[df_clean['text'].notna()]
    df_clean = df_clean[df_clean['text'].str.strip().astype(bool)]

    # Добавляем дополнительные фичи для анализа (из ноутбука)
    df_clean['text_length'] = df_clean['text'].apply(len)
    df_clean['word_count'] = df_clean['text'].apply(lambda x: len(str(x).split()))

    print(f"📊 Очищенный датасет: {df_clean.shape}")
    print(f"🎯 Распределение классов:\n{df_clean['label'].value_counts()}")
    print(f"📈 Доля спама: {df_clean['label'].mean():.3f}")

    # Ограничиваем размер для скорости (ИСПРАВЛЕННАЯ ЧАСТЬ)
    if len(df_clean) > 10000:
        # Используем стратифицированную выборку через train_test_split
        from sklearn.model_selection import train_test_split
        df_clean, _ = train_test_split(
            df_clean, 
            train_size=10000, 
            random_state=42, 
            stratify=df_clean['label']
        )
        print(f"⚡ Уменьшен датасет до {len(df_clean)} примеров для ускорения")

    texts = df_clean['text'].astype(str).values
    labels = df_clean['label'].astype(str).values

    return texts, labels, list(df_clean.columns)


def describe_labels(y_raw):
    """Описание распределения меток"""
    return pd.Series(y_raw).value_counts().astype(int).to_dict()


# ---------------------------
# Расширенный конструктор кандидатов (из ноутбука)
# ---------------------------
def build_candidates(
    ngram_range: Tuple[int, int],
    max_features: int,
    min_df: int,
    models: List[str],
) -> List[Candidate]:
    """Создает кандидатов моделей с улучшенными параметрами"""

    candidates: List[Candidate] = []

    # TF-IDF векторнаяizer для большинства моделей
    tfidf = TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=None if max_features <= 0 else max_features,
        stop_words='english',
        lowercase=True
    )

    # CountVectorizer для Naive Bayes
    count_vec = CountVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=None if max_features <= 0 else max_features,
        stop_words='english',
        lowercase=True
    )

    if "logreg" in models:
        pipe = Pipeline([
            ("tfidf", tfidf),
            ("clf", LogisticRegression(
                max_iter=1000,
                n_jobs=-1,
                class_weight='balanced',  # Добавлено из ноутбука
                random_state=42,          # Добавлено из ноутбука
                solver='lbfgs'
            ))
        ])
        grid = {"clf__C": [0.1, 0.5, 1.0, 2.0]}
        candidates.append(Candidate("logreg", pipe, grid))

    if "linearsvc" in models:
        pipe = Pipeline([
            ("tfidf", tfidf),
            ("clf", LinearSVC(
                class_weight='balanced',  # Критически важно для балансировки
                random_state=42,
                max_iter=1000
            ))
        ])
        grid = {"clf__C": [0.1, 0.5, 1.0, 2.0]}
        candidates.append(Candidate("linearsvc", pipe, grid))

    if "rf" in models:
        pipe = Pipeline([
            ("tfidf", tfidf),
            ("clf", RandomForestClassifier(
                n_estimators=100,        # Уменьшено для скорости
                n_jobs=-1,
                random_state=42,
                class_weight='balanced'
            ))
        ])
        grid = {"clf__max_depth": [None, 20, 40]}
        candidates.append(Candidate("rf", pipe, grid))

    if "naive_bayes" in models:
        pipe = Pipeline([
            ("count_vec", count_vec),
            ("clf", MultinomialNB())
        ])
        grid = {"clf__alpha": [0.1, 0.5, 1.0]}
        candidates.append(Candidate("naive_bayes", pipe, grid))

    if not candidates:
        raise ValueError("Список моделей пуст. Укажите хотя бы одну из: logreg, linearsvc, rf, naive_bayes")
    
    print(f"🎯 Создано {len(candidates)} кандидатов: {[c.name for c in candidates]}")
    return candidates


# ---------------------------
# Улучшенная оценка моделей
# ---------------------------
def evaluate_model(y_true, y_pred, y_proba, model_name):
    """Расширенная оценка модели (из ноутбука)"""
    from sklearn.metrics import roc_auc_score, average_precision_score
    
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    weighted_f1 = f1_score(y_true, y_pred, average='weighted')

    # ROC-AUC и PR-AUC
    if len(np.unique(y_proba)) > 1 and len(np.unique(y_true)) > 1:
        try:
            roc_auc = roc_auc_score(y_true, y_proba)
            pr_auc = average_precision_score(y_true, y_proba)
        except:
            roc_auc = 0.5
            pr_auc = 0.5
    else:
        roc_auc = 0.5
        pr_auc = 0.5

    cm = confusion_matrix(y_true, y_pred)

    results = {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'confusion_matrix': cm.tolist()
    }

    print(f"\n📊 РЕЗУЛЬТАТЫ: {model_name}")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   Macro F1: {macro_f1:.4f}")
    print(f"   Weighted F1: {weighted_f1:.4f}")
    print(f"   ROC-AUC: {roc_auc:.4f}")
    print(f"   PR-AUC: {pr_auc:.4f}")

    return results


# ---------------------------
# Улучшенный подбор и обучение
# ---------------------------
def select_and_fit(
    X: np.ndarray,
    y_ids: np.ndarray,
    candidates: List[Candidate],
    cv_splits: int,
    scoring_name: str,
    n_jobs: int,
) -> Tuple[Pipeline, Dict]:
    """Улучшенный подбор моделей с расширенной оценкой"""
    
    # Используем weighted F1 как в ноутбуке
    scorer = make_scorer(f1_score, average="weighted")
    
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

    best_score = -1.0
    best_name = None
    best_est = None
    per_model = {}

    for cand in candidates:
        print(f"\n🔍 Кандидат: {cand.name}")
        try:
            gs = GridSearchCV(
                cand.pipeline,
                param_grid=cand.param_grid,
                cv=cv,
                scoring=scorer,
                n_jobs=n_jobs if n_jobs != -1 else 1,  # Ограничиваем для стабильности
                verbose=1,
                refit=True,
            )
            gs.fit(X, y_ids)
            print(f"✅ Лучшая метрика (f1_weighted): {gs.best_score_:.6f}")
            print(f"⚙️ Лучшие параметры: {gs.best_params_}")

            per_model[cand.name] = {
                "best_score": float(gs.best_score_),
                "best_params": gs.best_params_,
            }

            if gs.best_score_ > best_score:
                best_score = float(gs.best_score_)
                best_name = cand.name
                best_est = gs.best_estimator_
                
        except Exception as e:
            print(f"❌ Ошибка при обучении {cand.name}: {e}")
            continue

    if best_est is None:
        raise RuntimeError("Не удалось обучить ни одну модель")
        
    summary = {
        "best_model": best_name,
        "best_score_f1_weighted": best_score,
        "models": per_model,
    }
    print(f"\n🎉 Выбрана модель: {best_name} (f1_weighted={best_score:.4f})")
    return best_est, summary


# ---------------------------
# Основная функция
# ---------------------------
def main():
    parser = argparse.ArgumentParser(description="Улучшенное обучение классификатора текста")
    parser.add_argument("--data", required=True, help="Путь к CSV с данными")
    parser.add_argument("--out", default="artifacts", help="Папка для сохранения артефактов")
    parser.add_argument("--ngram", nargs=2, type=int, default=[1, 2], metavar=("N_MIN", "N_MAX"),
                        help="Диапазон n-грамм (по умолчанию: 1 2)")
    parser.add_argument("--max-features", type=int, default=2000, help="Максимум признаков TF-IDF")
    parser.add_argument("--min-df", type=int, default=2, help="Минимальная частота токена")
    parser.add_argument("--cv", type=int, default=3, help="Число фолдов StratifiedKFold")  # Уменьшено для скорости
    parser.add_argument("--scoring", type=str, default="f1_weighted", help="Метрика для оптимизации")
    parser.add_argument("--n-jobs", type=int, default=1, help="Параллелизм")  # Уменьшено для стабильности
    parser.add_argument("--models", nargs="+", default=["logreg", "linearsvc", "naive_bayes"],
                        help="Список моделей: logreg, linearsvc, rf, naive_bayes")
    parser.add_argument("--test-size", type=float, default=0.2, help="Доля тестовых данных")
    
    args = parser.parse_args()

    print("🚀 ЗАПУСК УЛУЧШЕННОГО ОБУЧЕНИЯ")
    print("=" * 50)

    # 1) Загрузка и подготовка данных
    X_texts, y_raw, _ = load_dataset(args.data)
    print(f"📊 Загружено образцов: {len(X_texts)}")
    print("📈 Распределение классов:", describe_labels(y_raw))

    # 2) Кодирование меток
    le = LabelEncoder()
    y_ids = le.fit_transform(y_raw)
    id2label = {int(i): cls for i, cls in enumerate(le.classes_)}
    print(f"🏷️ Кодирование меток: {id2label}")

    # 3) Разделение на train/test (как в ноутбуке)
    X_train, X_test, y_train, y_test = train_test_split(
        X_texts, y_ids, test_size=args.test_size, random_state=42, stratify=y_ids
    )
    print(f"📚 Разделение данных: train={len(X_train)}, test={len(X_test)}")

    # 4) Кандидаты моделей
    ngram_range = (int(args.ngram[0]), int(args.ngram[1]))
    candidates = build_candidates(
        ngram_range=ngram_range,
        max_features=int(args.max_features),
        min_df=int(args.min_df),
        models=[m.lower() for m in args.models],
    )

    # 5) Подбор лучшей модели на тренировочных данных
    best_pipeline, summary = select_and_fit(
        X=X_train,  # Только тренировочные данные!
        y_ids=y_train,
        candidates=candidates,
        cv_splits=int(args.cv),
        scoring_name=args.scoring,
        n_jobs=int(args.n_jobs),
    )

    # 6) Финальная оценка на тестовых данных (как в ноутбуке)
    print("\n" + "=" * 50)
    print("📊 ФИНАЛЬНАЯ ОЦЕНКА НА ТЕСТОВЫХ ДАННЫХ")
    print("=" * 50)

    # Предсказания на тесте
    y_pred = best_pipeline.predict(X_test)
    
    # Получаем вероятности для оценки
    try:
        y_proba = best_pipeline.predict_proba(X_test)[:, 1]
    except:
        # Для LinearSVC используем decision function
        y_proba = best_pipeline.decision_function(X_test)
        y_proba = 1 / (1 + np.exp(-y_proba))  # Преобразуем в вероятности

    # Детальная оценка
    test_results = evaluate_model(y_test, y_pred, y_proba, f"{summary['best_model']} (Test)")
    
    # Добавляем тестовые результаты в summary
    summary["test_results"] = test_results
    summary["test_size"] = len(X_test)
    
    # Отчет классификации
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    summary["test_classification_report"] = report

    # 7) Сохранение артефактов
    os.makedirs(args.out, exist_ok=True)
    
    # Сохраняем модель
    joblib.dump(best_pipeline, os.path.join(args.out, "clf.joblib"))
    
    # Сохраняем метки
    with open(os.path.join(args.out, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(id2label, f, ensure_ascii=False, indent=2)
    
    # Сохраняем расширенный отчет
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n💾 Сохранено:")
    print(f"  - {os.path.join(args.out, 'clf.joblib')}")
    print(f"  - {os.path.join(args.out, 'labels.json')}")
    print(f"  - {os.path.join(args.out, 'report.json')}")

    # 8) Финальная информация
    print(f"\n🎯 ЛУЧШАЯ МОДЕЛЬ: {summary['best_model']}")
    print(f"📈 F1-score (weighted): {summary['best_score_f1_weighted']:.4f}")
    print(f"✅ Test Accuracy: {test_results['accuracy']:.4f}")
    print(f"🔮 Test ROC-AUC: {test_results['roc_auc']:.4f}")

    print("\n✨ Обучение завершено успешно!")


if __name__ == "__main__":
    main()