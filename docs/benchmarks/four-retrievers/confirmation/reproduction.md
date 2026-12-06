# Как повторить проверку трёх методов

Из корня репозитория можно пересчитать результаты без ключа ИТМО и без загрузки корпусов. Нужны зависимости проекта с extras `hotpot` и `e4`. Первый скрипт восстанавливает метрики по сырым ответам. Второй независимо пересчитывает точность, ссылки и токены, проверяет контрольные суммы запросов, точные парные тесты, поправку Холма и доступность исходных предложений.

```bash
export PYTHONPATH=src PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/three_retriever_confirmation.py score
.venv/bin/python scripts/three_retriever_verify.py
```

[Протокол и выборка](protocol.md) · [Реализации внешних алгоритмов и версии моделей](../reproduction.md) · [Состав корпуса](corpus.json)

## Сбор данных и поиск

- `questions.json.gz` содержит исходные вопросы, `queries.json.gz` — извлечённые графы и расход. Части `facts-*.json.gz` содержат новые заземлённые рёбра с номерами предложений и фактическим расходом извлечения. Для повторно использованных абзацев берём графы из прежнего [архива рёбер](../../source-budget/graph-inputs.json.gz).
- `documents.json.gz` сопоставляет хеш исходного абзаца с ID предложений. Порядок частей индекса содержится в `sources.json.gz`. Сохранены тексты и нумерация предложений, необходимые для пересчёта без новой генерации. `references.json.gz` и `reference-text.json.gz` содержат ответы и эталоны для оценивания. Поиск и читатель не загружают эти два архива.
- В архивах каждого метода `selected` — короткий исходный контекст, `expanded` — контроль с расширением и индивидуальным отбором, `pair` — основной вариант с расширением и надбавкой за связь. В `*-inputs.json.gz` сохраняется фактически переданный набор, в `*-answers.json.gz` — сырые ответы и расход, в `*-decisions.json.gz` — исходы по каждому вопросу. Калибровка `empty.json.gz` содержит длины тех же запросов без источников. В диагностическом архиве `gold-local-token-counts.json.gz` отдельно приведены длины пронумерованных эталонных контекстов по локальному токенизатору. Алгоритмы отбора этот архив не используют.
- Для MGRAG положительный контроль подаёт граф «Paris — capital of — France» и пять абзацев с точно таким же фактом. Отрицательный контроль передаёт пустой граф вопроса. Фиксируем, сработала ли остановка и сколько документов было просмотрено. Оба примера находятся вне выборки HotpotQA. [Результаты контроля](mgrag-control.json)

Для полной сборки нужны источники, авторские репозитории и локальные веса из [описания пилота](../reproduction.md). Для `freeze` нужны исходные вопросы HotpotQA и авторская тысяча G³RAG. Для `metadata` нужны исходные тексты HotpotQA и служебные данные корпуса source-budget. Приведённые выше команды подсчёта используют только файлы репозитория. Для воспроизведения от сохранённых графов начать с этапа `retrieve`. Для запуска генеративного извлечения, калибровки или читателя требуется доступ к Qwen3.8-27B.

```bash
.venv/bin/python scripts/three_retriever_inputs.py freeze
.venv/bin/python scripts/three_retriever_confirmation.py metadata
.venv/bin/python scripts/three_retriever_confirmation.py gold-budget
.venv/bin/python scripts/three_retriever_inputs.py extract
.venv/bin/python scripts/three_retriever_confirmation.py calibrate
.venv/bin/python scripts/three_retriever_confirmation.py retrieve simgrag
python scripts/three_retriever_confirmation.py prime
python scripts/three_retriever_confirmation.py check-mgrag
python scripts/three_retriever_confirmation.py retrieve mgrag
python scripts/three_retriever_confirmation.py retrieve ngmrag
for method in simgrag mgrag ngmrag; do
  .venv/bin/python scripts/three_retriever_confirmation.py read "$method"
done
```

В строках с `python` использовано окружение с ONNX Runtime, NumPy, scipy, NetworkX, RapidFuzz и torch, описанное в пилоте. `prime` заранее вычисляет BGE-векторы абзацев и использует общий дисковый кэш прошлых прогонов. Контрольные суммы исходного кода MGRAG и весов проверяются при загрузке. Сохранённая выдача фиксирует также решения при тайм-аутах, возможные различия численных библиотек и конкретные ответы внешней модели. Все подсчёты выполняются на одном и том же зафиксированном наборе. Тексты HotpotQA распространяются по CC BY-SA 4.0. [Источник данных](https://hotpotqa.github.io/)

Для диагностики доступности опор считаем строгие успехи на подмножестве с полным набором эталонных предложений в корпусе. Для MGRAG отдельно считаем число строгих успехов среди случаев остановки до пятого абзаца и среди случаев чтения всей пятёрки. Эти описательные разрезы используют те же ответы и не меняют три первичных сравнения. В стоимость аттестованных входов читателя включаем все попытки с известным расходом. В отдельной колонке считаем только финальный ответ на оставшийся после проверки бюджета вход.
