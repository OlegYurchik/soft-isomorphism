# Как повторить сравнение

Сначала сверить [состав выборок](transfer-protocol.md). Основной корпус восстанавливается из тех же 2627 абзацев и привязанных к предложениям троек, что и в [source-budget](../source-budget/results.md). Порядок и ID предложений общие для всех четырёх методов. Сохранены вопросы, исходные поисковые решения, контексты после проверки бюджета и ответы с фактическим расходом. Ключ доступа в архивы не входит.

## Версии и адаптации

| Компонент | Источник и режим |
|---|---|
| SimGRAG | [Код авторов](https://github.com/YZ-Cai/SimGRAG/tree/1dd95cc63240b19393f2527a775805c850a633a2), поиск подграфа по ранее сохранённому шаблону Qwen. Настройки Nomic, симметричное соседство, режим greedy, тайм-аут 15 с и привязка свидетельства к реальным фразам взяты из [предыдущего запуска](../../../scripts/source_budget_simgrag.py). |
| G³RAG в общем корпусе | [Авторский GeoGainGraph](https://github.com/zellee1998/G3RAG/blob/ff4e818c23c3d8eff4dab390800f354dac4ff5c5/geo_gain_graph.py). Вызываем build_graph и retrieve_exact_diffusion с параметрами sim_min 0,1, sim_max 0,7, beta 1, три начальных документа, итоговая пятёрка и node_rerank=False. Для работы на CPU локальный BGE заменяет авторские большие эмбеддинги. |
| Оригинальная выдача G³RAG | [Пять документов, конфигурация Qwen3](https://github.com/zellee1998/G3RAG/blob/ff4e818c23c3d8eff4dab390800f354dac4ff5c5/results/Qwen3/hotpotqa.jsonl). Во второй серии фиксируем фактический вывод поиска авторов. К нему подключаем общий читатель Qwen3.8-27B с нумерованными предложениями. [Корпус HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG/tree/d5c8329422e0a0b834a15874545cb6a74b4f9b26/reproduce/dataset) содержит 9811 абзацев. Тексты и исходные границы предложений сверяются при сборке. |
| MGRAG | [Код авторов](https://github.com/Wyb0627/MGRAG/blob/7fc670cd0ccd0d61f845bbfd8b062f7d0a31db70/MMRAG.py). Загружаем неизменённые функции graph_matching_stop_detection, _graph_matching_path и aggregate_embeddings и две функции сходства из utils.py. Хеши файлов проверяются при загрузке. Передаём текстовые графы и эмбеддинги через объекты NetworkX. Обвязка просматривает до пяти абзацев в порядке BGE, использует общий экстрактор и общую привязку к источникам. Графовые состояния vLLM, исходные мультимодальные документы и исходный генератор авторов здесь не запускаются. |
| NGM-RAG | [Статья, раздел 4.2](https://arxiv.org/pdf/2607.11159) и [страница первого автора](https://winstonchen1.github.io/publication/2026-WISA). На дату проверки в публичном списке репозиториев первого автора и в поиске GitHub по названию реализации NGM-RAG не обнаружили. Написали вариант LightGCN по формулам с двумя коэффициентами 1,0 и top-5 на каждый узел вопроса. Выбор числа шагов, сбор описаний из предложений, нормировка расстояния Левенштейна и привязка сущностей к источникам — наши решения. |
| Модели | [BGE-small-en-v1.5 ONNX](https://huggingface.co/Xenova/bge-small-en-v1.5/tree/ea104dacec62c0de699686887e3f920caeb4f3e3), CLS, L2, до 512 токенов. [MiniLM и контрольные суммы](../../bridge-matching/reproduction.md), [токенизатор Qwen и бюджет](../text-graph-path/answer-confirmation/results.md). |

## Пересчёт и повторный запуск

Для подсчёта по архивам из корня проекта нужны extras hotpot и e4. Эталонные ответы и ссылки на выбранные вопросы входят в [архив разметки](evaluation-references.json.gz). Индексы предложений хранятся частями в порядке сквозных идентификаторов. Пересчёт по сохранённой выдаче работает без обращений к читателю и без внешних корпусов. Выполнить

```bash
PYTHONPATH=src .venv/bin/python scripts/four_retrievers_score.py
```

Для повторного извлечения эталонов из первоисточников нужны файл HotpotQA data/hotpotqa/validation.parquet и оригинальные результаты G³RAG в data/evaluation/g3rag-author/results/Qwen3/hotpotqa.jsonl. Команда `scripts/four_retrievers_score.py --snapshot-references` с тем же интерпретатором заново собирает архив разметки. Оценивание использует эталоны лишь после формирования всех входов читателя.

Для полной сборки дополнительно подготовить три закреплённых авторских репозитория в data/evaluation/{simgrag-author,g3rag-author,mgrag-author}, Nomic и данные старого source-budget. Файлы BGE onnx/model_quantized.onnx и tokenizer.json поместить под именами model.onnx и tokenizer.json в data/models/external-bge-small/. Два файла HippoRAG hotpotqa.json и hotpotqa_corpus.json поместить в data/evaluation/four-retrievers/. Скрипты сверяют контрольные суммы при чтении.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/four_retrievers.py ours
.venv/bin/python scripts/four_retrievers.py simgrag
.venv/bin/python scripts/four_retrievers.py simgrag-transfer
for method in g3rag mgrag ngmrag; do
  python scripts/four_retrievers_graphs.py "$method"
done
.venv/bin/python scripts/four_retrievers_release.py
.venv/bin/python scripts/four_retrievers_read.py path --calibrate
.venv/bin/python scripts/four_retrievers_read.py g3-release --calibrate
for method in path simgrag-transfer g3rag mgrag ngmrag g3-release; do
  .venv/bin/python scripts/four_retrievers_read.py "$method"
done
.venv/bin/python scripts/four_retrievers_score.py
```

Команда для трёх внешних графовых адаптеров использует окружение с ONNX Runtime 1.31.1, tokenizers 0.23.3, NetworkX 3.7, NumPy, PyArrow, scipy 1.17.0, RapidFuzz 3.11.0, igraph 0.11.9, torch 2.15 и openai. Для оригинального SimGRAG используются зависимости закреплённого адаптера из предыдущего опыта. Повторный запуск читателя требует доступа к модели ИТМО. Для поведения при тайм-аутах SimGRAG, ошибках формата и повторных вызовах первичными считаются сохранённые фактические ответы и статусы.

Тексты HotpotQA доступны по лицензии CC BY-SA 4.0. [Источник](https://hotpotqa.github.io/)

## Полная пятёрка и короткий контекст на следующих 772 вопросах

[Состав и критерии](g3-extension-protocol.md) зафиксированы отдельным коммитом. Ранжирование учитывает только вопрос, поиск авторов и корпус. Разметка хранится в отдельном архиве и используется при оценивании. Команда prepare сверяет все 3860 абзацев с текстом корпуса и проверяет отсутствие повторов между исследуемыми выборками по ID и тексту. При подсчёте проверяется, что полный исходный текст сохранился на всех вопросах. Сохранённые ответы позволяют выполнить только последнюю строку без внешнего API.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/g3rag_pair_extension.py prepare
.venv/bin/python scripts/four_retrievers_read.py g3-extension --calibrate
.venv/bin/python scripts/g3rag_pair_extension.py rank
.venv/bin/python scripts/four_retrievers_read.py g3-extension
.venv/bin/python scripts/four_retrievers_score.py --g3-extension
```
