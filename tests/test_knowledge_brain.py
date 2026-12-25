from nexora_tools.knowledge_brain import KnowledgeBrain, safe_calculate

def test_brain_answers_rephrased_question():
    brain=KnowledgeBrain()
    result=brain.answer("Can you tell me what a planet is?")
    assert result and "orbits a star" in result["answer"]

def test_brain_handles_math_without_eval_injection():
    assert safe_calculate("What is 12 times 8?") == "96"
    assert safe_calculate("__import__('os').system('echo bad')") is None

def test_unknown_question_is_not_guessed():
    brain=KnowledgeBrain()
    assert brain.answer("What is the exact population of Mars today?") is None
