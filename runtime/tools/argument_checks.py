"""Read captured arguments and reject ambiguous JSON and flags."""
import json

def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode_json(text, location):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key {key!r} in {location}")
            result[key] = value
        return result
    def bad_constant(value):
        raise ValueError(f"Non-JSON constant {value} in {location}")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=bad_constant)


def read_json(path):
    return decode_json(path.read_text(), str(path))


def flag(argv, name, default=None):
    require(argv.count(name) <= 1, "Ambiguous repeated command option: " + name)
    if name not in argv:
        return default
    index = argv.index(name)
    require(index + 1 < len(argv), "Missing command option value: " + name)
    return argv[index + 1]
