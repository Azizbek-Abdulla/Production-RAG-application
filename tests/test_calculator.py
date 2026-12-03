from tools.calculator import calculate


def test_calculator_arithmetic() -> None:
    assert calculate.invoke({"expression": "1 + 2*3 + 5**3"}) == "132"
    assert calculate.invoke({"expression": "-10 / 4"}) == "-2.5"
    assert calculate.invoke({"expression": "(10 + 5) // 4"}) == "3"


def test_calculator_edge_cases() -> None:
    assert "zero" in calculate.invoke({"expression": "10 / 0"}).lower()
    assert "exceed" in calculate.invoke({"expression": "2**5000"}).lower()
    assert "exceeds" in calculate.invoke({"expression": "1+" * 150}).lower()


def test_calculator_blocks_unsafe_code() -> None:
    malicious = "__import__('os').system('ls')"
    result = calculate.invoke({"expression": malicious})
    assert "error" in result.lower()
