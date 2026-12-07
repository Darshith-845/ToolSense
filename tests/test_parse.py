from eval.parse import parse_call


def call(name, arguments, n_calls=1):
    return {"name": name, "arguments": arguments, "n_calls": n_calls}


def test_tagged_block():
    text = '<tool_call>\n{"name": "get_ip_location", "arguments": {"ip": "8.8.8.8"}}\n</tool_call>'
    assert parse_call(text) == call("get_ip_location", {"ip": "8.8.8.8"})


def test_extra_text_around_tags():
    text = 'Sure, let me look.\n<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>\nDone!'
    assert parse_call(text) == call("f", {"x": 1})


def test_untagged_json():
    text = 'I will call {"name": "f", "arguments": {"x": [1, 2]}} now.'
    assert parse_call(text) == call("f", {"x": [1, 2]})


def test_broken_json_is_none():
    assert parse_call('<tool_call>{"name": "f", "arguments": {"x": 1}</tool_call>') is None
    assert parse_call('{"name": "f", "arguments": ') is None
    assert parse_call("no json here") is None


def test_arguments_as_json_string():
    text = '<tool_call>{"name": "f", "arguments": "{\\"x\\": 1}"}</tool_call>'
    assert parse_call(text) == call("f", {"x": 1})


def test_parameters_instead_of_arguments():
    text = '<tool_call>{"name": "f", "parameters": {"x": 1}}</tool_call>'
    assert parse_call(text) == call("f", {"x": 1})


def test_missing_arguments_is_empty_dict():
    assert parse_call('<tool_call>{"name": "f"}</tool_call>') == call("f", {})


def test_arguments_null_is_none():
    assert parse_call('<tool_call>{"name": "f", "arguments": null}</tool_call>') is None


def test_invalid_argument_string_is_none():
    assert parse_call('<tool_call>{"name": "f", "arguments": "{x: 1"}</tool_call>') is None


def test_multiple_calls_first_scored():
    tagged = ('<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>\n'
              '<tool_call>{"name": "b", "arguments": {}}</tool_call>')
    assert parse_call(tagged) == call("a", {"x": 1}, n_calls=2)
    # n_calls counts attempts: a broken later block still counts
    second_broken = '<tool_call>{"name": "a"}</tool_call><tool_call>{"name": </tool_call>'
    assert parse_call(second_broken) == call("a", {}, n_calls=2)
    untagged = '{"name": "a", "arguments": {}} {"name": "b", "arguments": {}} {"name": "c"}'
    assert parse_call(untagged) == call("a", {}, n_calls=3)


def test_two_objects_in_one_block_is_none():
    # a block must be exactly one JSON object
    assert parse_call('<tool_call>{"name": "a", "arguments": {}}\n{"name": "b", "arguments": {}}</tool_call>') is None


def test_json_outside_tags_ignored_when_tags_exist():
    text = ('{"name": "outside", "arguments": {}}\n'
            '<tool_call>{"name": "inside", "arguments": {"y": 2}}</tool_call>\n'
            '{"name": "after", "arguments": {}}')
    assert parse_call(text) == call("inside", {"y": 2})
    # tags exist but hold nothing valid: outside JSON must not rescue it
    assert parse_call('{"name": "outside"} <tool_call>oops</tool_call>') is None


def test_no_nested_name_rescue():
    broken = '{"name": "create_user", "arguments": {"user": {"name": "Bob"}, "tags": ['
    assert parse_call(f"<tool_call>{broken}</tool_call>") is None
    assert parse_call(broken) is None


def test_first_block_broken_second_valid_is_none():
    text = ('<tool_call>{"name": "a", "arguments": {"x": </tool_call>'
            '<tool_call>{"name": "b", "arguments": {}}</tool_call>')
    assert parse_call(text) is None


def test_text_inside_tags_around_json_is_none():
    assert parse_call('<tool_call>Calling: {"name": "f", "arguments": {}}</tool_call>') is None
    assert parse_call('<tool_call>{"name": "f", "arguments": {}} done</tool_call>') is None


def test_untagged_stray_brace_before_json_is_none():
    assert parse_call('Use the {best tool: {"name": "f", "arguments": {"x": 1}}') is None
