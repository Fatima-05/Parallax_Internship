import json

from src.tools import run_tool, tool_specs


def calc(expression):
    return run_tool("calculator", json.dumps({"expression": expression}))


def test_calculator_basic():
    assert calc("(12.5 * 4) / 2") == "25.0"


def test_calculator_functions():
    assert calc("sqrt(144) + 2**3") == "20.0"


def test_calculator_blocks_code():
    assert calc("__import__('os').system('dir')").startswith("Error")


def test_calculator_division_by_zero():
    assert calc("1/0").startswith("Error")


def test_huge_exponent_blocked():
    assert calc("9**9**9").startswith("Error")


def test_unknown_tool():
    assert run_tool("delete_files", "{}").startswith("Error: unknown tool")


def test_malformed_json():
    assert run_tool("calculator", "{not json").startswith("Error: invalid arguments")


def test_missing_argument():
    assert run_tool("calculator", "{}").startswith("Error: invalid arguments")


def test_extra_argument_rejected():
    assert run_tool("calculator", '{"expression": "1+1", "x": 1}').startswith(
        "Error: invalid arguments"
    )


def test_value_out_of_range():
    assert run_tool("search_papers", '{"query": "black holes", "k": 50}').startswith(
        "Error: invalid arguments"
    )


def test_specs_list_all_tools():
    names = [spec["function"]["name"] for spec in tool_specs()]
    assert names == ["search_papers", "calculator", "web_search"]
