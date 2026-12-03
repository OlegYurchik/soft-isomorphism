# Научный статус

Дата обновления: 03.12.2026.

Тема: мягкое сопоставление графа запроса/документа с графом знаний или
извлечённым графом документов для graph-guided RAG.

## Что установлено экспериментально

- На FactKG подтверждён селективный pipeline `B1 → graph fallback` для
  случаев, где B1-reader вернул `UNKNOWN`; этот результат относится к fact
  verification и не доказывает перенос на QA.
- На HotpotQA создан training-free graph-aware retriever: exact-title seed,
  query-guided paragraph frontier, grounded triples, contextual
  edge-to-path matching длины 1–2 и evidence budget 5.
- На confirmation-180 Answer F1 вырос на 2,17 п.п., но статистически значимый
  эффект не подтверждён (`p=0,193`, CI включает ноль).
- На финальном evaluation-500 Supporting F1 достоверно вырос на 3,06 п.п.
  (`p≈1,0×10⁻⁵`), однако Answer F1 вырос лишь на 0,29 п.п. (`p=0,777`,
  95% CI `[−1,71; +2,27]` п.п.). Главная end-to-end гипотеза не подтверждена.
- Graph extraction для evaluation-500 потребовал 2 230 Qwen calls и
  1 781 453 токена. При текущем качестве ответа overhead не оправдан.

## Статус новизны

Повторный поиск выявил прямые аналоги, отсутствовавшие в ранней таблице:
SAFE уже допускает query edge → KG path, а MGRAG сочетает semantic path
matching с lazy query-specific graph construction. Поэтому нельзя заявлять
новизну самого принципа мягкого edge-to-path matching или ленивого построения
графа.

Допустимая узкая формулировка текущего вклада: воспроизводимая text-only,
training-free и provenance-preserving реализация с фиксированным бюджетом,
component controls и независимой парной оценкой качества/стоимости. На
HotpotQA она дала положительный retrieval result, но отрицательный
end-to-end result.

Подробности: [`hotpotqa-pilot-design.md`](hotpotqa-pilot-design.md) и
[`related-work-audit-2026-11-24.md`](related-work-audit-2026-11-24.md).

## Следующая гипотеза после targeted audit

Идея отображать одну query node в связное множество document nodes не может
заявляться как новый общий вид matching: существуют many-to-many graph
matching, graph-minor branch sets и path homomorphism; HyperPathsRAG,
HEAR-RAG, ReGraphRAG и FlowRAG закрывают значительную часть n-ary,
fragmentation, provenance и multi-granularity мотивации.

Рабочий кандидат `H13-R` проверяет не новизну самой конструкции, а
**устойчивость к representation granularity shift**: при неизменном текстовом
evidence и контролируемых node split, node merge и relation reification
bounded semantic branch-set matcher должен терять меньше качества, чем
point-valued path matcher, top-k union и mention contraction при одинаковом
evidence budget. До выполнения stop/go checks это не подтверждённый вклад.

Подробности:
[`targeted-literature-audit-fiber-matching-2026-11-24.md`](targeted-literature-audit-fiber-matching-2026-11-24.md).

## Проверенная гипотеза H14

H13-R оставлен как диагностический benchmark, а не основной алгоритмический
вклад. Более сильная гипотеза `H14` — **certified provenance-constrained soft
matching**. Matcher должен возвращать не только evidence, но и sound
сертификат того, что выбранные исходные предложения не изменятся при любом
допустимом provenance-preserving исправлении extracted graph в пределах
заданного edit radius. При отсутствии сертификата возвращается минимальный
failure witness.

Targeted search нашёл certified GNN, visual graph matching и обычный RAG, а
также uncertain subgraph matching, но не точный аналог сертификации
semantic evidence-chain retrieval под extraction-equivalent graph rewrites.
Новизна предварительная; перед claim «first» нужен systematic review.

Falsification pilot проведён на 100 eligible HotpotQA examples без новых LLM
calls. Exact drop-one-triple certificate был sound относительно exhaustive
oracle, но coverage составила только 14%. Certified subset имел Supporting F1
0.2460 против 0.4168 у uncertified subset и 0.2945 у raw-margin control при
той же coverage. Сертификат преимущественно выделял BM25-dominated outputs с
меньшим числом graph-first sentences, то есть graph-independence, а не
correctness.

По заранее заданным stop/go criteria эмпирическая H14 не поддержана и не
должна расширяться на более строгие perturbation sets. Дизайн и результат:
[`h14-certified-soft-matching-hypothesis.md`](h14-certified-soft-matching-hypothesis.md),
[`h14-certified-soft-matching-pilot.md`](h14-certified-soft-matching-pilot.md).

## Устойчивость к разной детализации графа

Проверили сопоставление со связными группами из 1–3 вершин на 60 вопросах
HotpotQA development. На 50 доступных графах прежний поиск путей в среднем
сохранил качество после трёх преобразований. Групповое сопоставление дало
разницу изменений +1,00 п.п. Supporting F1 с парным p = 0,375 и потребовало
примерно вдвое больше времени поиска (1,99× и 2,02×). Критерий перехода к масштабированию
не выполнен. Для объединения естественных вариантов названия в пилоте не
нашлось подходящих пар. [Протокол и результаты](hotpotqa-granularity-pilot.md).

## Где теряются подтверждения на HotpotQA

На 60 вопросах разработки разобрали все 60 пропущенных эталонных предложений.
В 23 случаях графовый поиск не выбрал нужную статью. Для девяти вручную
проверенных пар имён слияние вершин не вернуло ни одного предложения сверх
контроля с перестановкой имён. Мягкое сопоставление имени вершины с заголовком
статьи оказалось перспективнее. На других 120 вопросах разработки оно дало
168 из 240 нужных статей против прежних 163 при том же лимите в четыре статьи.
Нашлись шесть нужных статей, потеряна одна. Парный критерий знаков даёт
p = 0,125. В выдачу для ответа попали пять дополнительных эталонных предложений.
Supporting F1 вырос с 38,08% до 39,10% (p = 0,25), Answer F1 снизился с
67,24% до 66,41%, точных ответов стало 66 вместо 67. У одного вопроса
о сравнении двух групп нужная статья вошла в четвёрку, но модель получила
сведения лишь об одной группе. Следующая проверка — наличие нужного
свойства обоих объектов в пяти предложениях. [Разбор и результаты](hotpotqa-missed-support-audit.md).

## Проверка двух опор для сравнения объектов

На тех же 120 вопросах разработки объединили поиск по исходным предложениям
двух статей и резервирование места для каждого объекта. Условия применимости
выполнились у 24 вопросов. Обе эталонные опоры нашлись у 59 из 120 вопросов
против прежних 52, точных ответов стало 69 вместо 66. Контроль с первыми
предложениями дал обе опоры у 61 вопроса, а резервирование места среди
источников графовых связей без расширения дало 70 точных ответов. Критерий
масштабирования комбинации не выполнен. [Протокол, примеры и все варианты](hotpotqa-two-object-pilot.md).
