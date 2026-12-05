import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from factkg_simgrag_certificate import name_index, verify_claim  # noqa: E402


def test_full_relation_can_reverse_arguments_without_reversing_the_evidence():
    kg = {"Pasta": {"ingredient": ["Olive_oil"]}, "Olive_oil": {}}
    text = "Olive oil is an ingredient in Pasta!"
    result = verify_claim(text, kg, name_index(kg, [text]), {"ingredient"}, None)
    assert result["evidences"] == [[("Pasta", "ingredient", "Olive_oil")]]
    assert result["answer_llm_output"] == "True"


def test_baseline_receives_the_original_text_on_negation_extra_clause_or_ambiguous_entity():
    kg = {"Alice": {"birthPlace": ["Paris"]}, "Paris": {}, "PARIS": {}}
    texts = [
        "Alice was not born in Paris.",
        "Alice was born in Paris and married in 1990.",
        "Alice was born in Paris.",
    ]
    names = name_index(kg, texts)
    called = []
    for text in texts:
        assert verify_claim(text, kg, names, {"birthPlace"}, called.append) is None
    assert called == texts
