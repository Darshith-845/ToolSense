from eval.parse import parse_call
cases = [
    ('<tool_call>\n{"name":"f","arguments":{"x":1}}\n</tool_call>', "f", 1),
    ('Sure! <tool_call>{"name":"f","arguments":{"x":1}}</tool_call> Done.', "f", 1),
    ('{"name":"f","arguments":{"x":1}}', "f", 1),
    ('<tool_call>{"name":"f","arguments":{"x":1}</tool_call>', None, None),
    ('{"name":"f","arguments":"{\\"x\\": 1}"}', "f", 1),
    ('<tool_call>{"name":"f","arguments":{}}</tool_call><tool_call>{"name":"g","arguments":{}}</tool_call>', "f", 2),
    ("I can't help with that.", None, None),
    ('{"name":"f","parameters":{"x":1}}', "f", 1),
    ('{"name":"f"}', "f", 1),
    ('{"name":"f","arguments":"not json"}', None, None),
    ('<tool_call>{"name":"create_user","arguments":{"user":{"name":"Bob"},"tags":[</tool_call>', None, None),
    ('<tool_call>{"name":"f","arguments":{</tool_call><tool_call>{"name":"g","arguments":{}}</tool_call>', None, None),
]
for i, (text, name, n) in enumerate(cases, 1):
    r = parse_call(text)
    got = (r["name"], r["n_calls"]) if r else (None, None)
    print(i, "OK " if got == (name, n) else "FAIL", got)