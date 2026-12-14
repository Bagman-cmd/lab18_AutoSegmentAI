# AutoSegment AI — Интеллектуальная система классификации ценового сегмента автомобилей

Итоговый проект по лабораторной работе №18.  
Интеллектуальная система определяет ценовой сегмент подержанного автомобиля (`Budget`, `Mid-range`, `Premium`) по его техническим характеристикам, оценивает уверенность прогноза, объясняет значимость признаков и обрабатывает некорректный пользовательский ввод.

## Основные результаты

- **Датасет:** `used_cars_prepared.csv` (на базе Kaggle *Used Car Price Prediction Dataset*, CC0, $N = 4009$).
- **Разбиение:** стратифицированное `Train / Val / Test` — `2405 / 802 / 802` (`60% / 20% / 20%`), `RANDOM_STATE = 42`.
- **Baseline:** `LogisticRegression` — `F1-macro (val) = 0.7509`.
- **Основная модель:** `RandomForestClassifier` (100 деревьев, отбор `Top-50` признаков по `X_train`) — `F1-macro (val) = 0.8281`.
- **Финальная оценка на тесте (однократно):**
  - `Accuracy = 0.82`
  - `F1-macro = 0.81` (`Precision = 0.82`, `Recall = 0.80`)
  - `Budget`: F1 = `0.84` | `Mid-range`: F1 = `0.83` | `Premium`: F1 = `0.77`
- **Оптимизация порога (`Premium`):** подбор на валидации (`t = 0.45`) снизил бизнес-стоимость ошибок на тесте на **6.4%** (с `249` до `233` усл. ед.).
- **Тестирование:** пройдено `10/10` сценариев (5 обычных, 3 сложных, 2 некорректных — `0 FAIL`).

## Структура репозитория

```text
├── lab18_complete.ipynb                                  # Полный исполняемый блокнот проекта
├── used_cars_prepared.csv                                # Подготовленный набор данных
├── intelligent_system_model.joblib                       # Сохранённый артефакт модели и метаданных
├── LR18_Отчет_Интеллектуальная_система_оценки_авто.docx  # Отчёт по проекту
├── LR18_Презентация_AutoSegment_AI.pptx                  # Презентация для защиты
└── README.md                                             # Описание проекта
```

## Быстрый запуск (воспроизведение)

### 1. Локально (Jupyter Notebook / JupyterLab)

```bash
pip install numpy pandas scikit-learn matplotlib seaborn joblib ipywidgets
jupyter notebook lab18_complete.ipynb
```

Выполните все ячейки последовательно (**Kernel → Restart & Run All**). После выполнения автоматически сформируется артефакт `intelligent_system_model.joblib` и запустится интерактивная форма `ipywidgets`.

### 2. В Google Colab

1. Загрузите `lab18_complete.ipynb` в Google Colab.
2. Поместите файл `used_cars_prepared.csv` в корневую папку сессии Colab (вкладка **Files** слева).
3. Нажмите **Runtime → Run all**.

## Требования к окружению

- Python 3.10+
- `numpy >= 1.24`, `pandas >= 2.0`, `scikit-learn >= 1.3`
- `matplotlib >= 3.7`, `seaborn >= 0.12`, `joblib >= 1.3`, `ipywidgets >= 8.0`
