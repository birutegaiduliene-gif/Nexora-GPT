from nexora_tools.knowledge_brain import KnowledgeBrain, safe_calculate

def test_brain_answers_rephrased_question():
    brain = KnowledgeBrain()
    result = brain.answer("Can you tell me what a planet is?")
    assert result and "orbits a star" in result["answer"]

def test_brain_handles_typo_and_synonym():
    brain = KnowledgeBrain()
    result = brain.answer("Can you explain codng?")
    assert result and "instructions" in result["answer"]

def test_brain_handles_math_without_eval_injection():
    assert safe_calculate("What is 12 times 8?") == "96"
    assert safe_calculate("What is 10% of 50?") == "5"
    assert safe_calculate("square root of 81") == "9"
    assert safe_calculate("2 to the power of 3") == "8"
    assert safe_calculate("__import__('os').system('echo bad')") is None

def test_unknown_question_is_not_guessed():
    brain = KnowledgeBrain()
    assert brain.answer("What is the exact population of Mars today?") is None

def test_brain_handles_rephrased_science_question():
    brain = KnowledgeBrain()
    result = brain.answer("Why do things fall down?")
    assert result is None  # not in the corpus: do not invent an explanation
