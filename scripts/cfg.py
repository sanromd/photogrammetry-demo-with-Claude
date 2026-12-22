"""Print one value from config.toml for shell scripts.  Usage: python cfg.py config.toml section.key"""
import sys, json, tomllib
c = tomllib.load(open(sys.argv[1], "rb"))
v = c
for k in sys.argv[2].split("."):
    v = v[k]
print(json.dumps(v) if isinstance(v, (list, dict)) else str(v).lower() if isinstance(v, bool) else v)
