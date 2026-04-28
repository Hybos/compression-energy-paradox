"""Plantillas few-shot para aumentar el contexto de cada prompt.

Rationale: los prompts nativos de HumanEval/MBPP/GSM8K son cortos (~100-300 tokens).
Para dar margen real a la compresión (r=0.3 = 30% de tokens) envolvemos cada query
con una instrucción estándar + 2-3 ejemplos few-shot del mismo benchmark, de forma
que el prompt final alcance ~800-1.500 tokens. La envoltura es idéntica y
determinista para todas las queries de un mismo benchmark, por lo que el efecto
diferencial entre ratios queda aislado.
"""

from __future__ import annotations

HUMANEVAL_FEW_SHOT = """You are a senior Python engineer. Given a function signature and docstring,
return ONLY the body of the function that satisfies the docstring. Do not restate the signature.
Do not write explanations. Do not wrap in code fences.

### Example 1
Signature:
def add(a: int, b: int) -> int:
    \"\"\"Return the sum of a and b.
    >>> add(2, 3)
    5
    \"\"\"

Body:
    return a + b

### Example 2
Signature:
from typing import List
def unique_sorted(xs: List[int]) -> List[int]:
    \"\"\"Return the sorted list of unique integers in xs.
    >>> unique_sorted([3, 1, 2, 3, 1])
    [1, 2, 3]
    \"\"\"

Body:
    return sorted(set(xs))

### Example 3
Signature:
def reverse_words(s: str) -> str:
    \"\"\"Return the string with the order of words reversed.
    Words are separated by single spaces.
    >>> reverse_words("hello world")
    'world hello'
    \"\"\"

Body:
    return " ".join(s.split()[::-1])

### Now complete this one
Signature:
{core_prompt}

Body:
"""

MBPP_FEW_SHOT = """You are a senior Python engineer. Given a natural-language specification,
return ONLY the Python function that satisfies it. Do not write explanations. Do not wrap in code fences.
The function name MUST match the name used in the tests.

### Example 1
Spec: Write a function to compute the factorial of a non-negative integer n.
Tests will call: factorial(5) == 120

Answer:
def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)

### Example 2
Spec: Write a function to return the number of vowels in a string.
Tests will call: count_vowels('hello') == 2

Answer:
def count_vowels(s):
    return sum(1 for c in s.lower() if c in 'aeiou')

### Example 3
Spec: Write a function to return the list of common elements between two lists.
Tests will call: common_list([1,2,3],[2,3,4]) == [2,3]

Answer:
def common_list(a, b):
    return sorted(set(a) & set(b))

### Now complete this one
Spec: {core_prompt}
Tests will call: {expected_signal}(...)

Answer:
"""

GSM8K_FEW_SHOT = """You are a careful math tutor. For each problem, think step by step,
then output the final numeric answer on a new line prefixed by '####'.

### Example 1
Problem: Janet has 3 apples. She buys 7 more and gives 2 to her brother. How many apples does she have?
Reasoning: Start with 3. Add 7: 3+7=10. Subtract 2: 10-2=8.
#### 8

### Example 2
Problem: A car travels 60 km in 1.5 hours. What is its average speed in km/h?
Reasoning: speed = distance / time = 60 / 1.5 = 40.
#### 40

### Example 3
Problem: If a shirt costs $20 and there is a 15% discount, what is the final price?
Reasoning: Discount = 20 * 0.15 = 3. Final = 20 - 3 = 17.
#### 17

### Now solve this
Problem: {core_prompt}
Reasoning:
"""

TEMPLATES = {
    "few_shot_humaneval": HUMANEVAL_FEW_SHOT,
    "few_shot_mbpp": MBPP_FEW_SHOT,
    "few_shot_gsm8k": GSM8K_FEW_SHOT,
}


def render(query: dict) -> str:
    """Render the full prompt for a query using its associated template."""
    template = TEMPLATES[query["prompt_template"]]
    return template.format(
        core_prompt=query["core_prompt"],
        expected_signal=query.get("expected_signal", ""),
    )
