# Run from the backend/ folder:  python -m app.test_llm_guard

from app.llm_guard import is_valid_question

# Questions to test
test_questions = [
    "what is love?",
    "banana?",
    "joke please",
    "what's this?",
    "is this a chest xray?",
    "how are you?",
    "CT or MRI?",
    "yes?",
    "abnormal?",
    "is there a tumor in the lung?",
]

for q in test_questions:
    result = is_valid_question(q)
    print(f"{'ACCEPT' if result['valid'] else 'REJECT'}  {q!r:35} {result['message']}")
