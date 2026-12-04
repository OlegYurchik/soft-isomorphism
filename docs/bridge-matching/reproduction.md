# Воспроизведение проверки промежуточного объекта

Все команды выполняются из корня репозитория в ветке задачи № 19. Установить зависимости проекта с `uv sync --extra hotpot --extra e4`. Использованы CPU ONNX, один закреплённый ранжировщик и Qwen3.8-27B из ИТМО. Для запуска с пустым модельным кэшем скрипты используют тот же источник учётных данных KiloCode, что и предыдущие опыты. Учётные данные не входят в артефакты.

## Данные и модель

Скачать файлы из ревизии HotpotQA `1908d6afbbead072334abe2965f91bd2709910ab`, конфигурация `distractor`. Положить `train-00000-of-00002.parquet`, `train-00001-of-00002.parquet`, `validation-00000-of-00001.parquet` в `data/hotpotqa/` под именами `train-0.parquet`, `train-1.parquet`, `validation.parquet`. [Файлы HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor).

Скачать `onnx/model_quint8_avx2.onnx` и `tokenizer.json` в `data/models/msmarco-bridge/` под именами `model.onnx` и `tokenizer.json`. Контрольные суммы записаны в протоколе. [Закреплённая ревизия ранжировщика](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) · [Протокол](protocol.md).

## Запуск

```bash
export PYTHONPATH=src
export TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/hotpotqa_bridge_split.py 1
.venv/bin/python scripts/hotpotqa_bridge_matching.py --group development --fetch
for group in confirmation replication; do
  .venv/bin/python scripts/hotpotqa_bridge_matching.py --group "$group" --answers --fetch
  .venv/bin/python scripts/hotpotqa_bridge_direct.py --group "$group" --fetch
done
make check
```

Первая команда со скриптом проверяет выборку по исходным полям. Главный скрипт начинает с одинаковых входных данных для всех вариантов и проверяет размер выданной пятёрки. Основные результаты находятся в `data/evaluation/hotpotqa-bridge/1/<группа>/summary.json` и `cases.tsv`. Прямой выбор модели сохраняет индивидуальные оценки в `direct/scores.jsonl`. Разбиения вопроса, численные оценки ранжировщика и ответы читателя кэшируются раздельно. Для повторной оценки с заполненным кэшем убрать `--fetch`.

## Проверка без вызовов Qwen

В репозитории сохранён архив `docs/bridge-matching/attempt-1-cache.tar.gz` с модельными прогнозами опыта. После загрузки исходных данных и весов распаковать архив в каталог кэша и запустить обе программы без `--fetch`. Архив содержит разбиения вопросов, оценки предложений и ответы читателя. Он не содержит исходные наборы данных и токены доступа.

```bash
mkdir -p data/evaluation/hotpotqa-bridge
tar -xzf docs/bridge-matching/attempt-1-cache.tar.gz -C data/evaluation/hotpotqa-bridge
```

В файле `attempt-1-cases.tsv` каждая строка задаёт метод и один вопрос. Поля `evidence` и `gold_evidence` хранят пары «заголовок, номер предложения с нуля». Поле `both` фиксирует получение хотя бы одного эталонного предложения из обеих статей, `answer_em` — точное нормализованное совпадение. Строки с одинаковым идентификатором можно сравнивать попарно.
