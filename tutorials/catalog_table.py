"""Print Markdown from the installed registry with python tutorials/catalog_table.py."""
from omnimo.catalog import CATALOG

print("# Local adapter catalog\n")
print("Each pattern starts at the supplied raw folder. File parsers take a path.")
print("Only 100STYLE offers an optional archive download.")
print("A layout check cannot establish usage rights,")
print("release identity, complete content or scientific comparability.\n")
print("| Input | Parser or layer | Recipe | Required below raw | Additional inputs | Evidence | Limits |")
print("|---|---|---|---|---|---|---|")
for key, spec in sorted(CATALOG.items()):
    name = f"[{key}]({spec['source']})" if spec["source"] else key
    patterns = "<br>".join(f"`{p}`" for p in spec["required"])
    extra = "<br>".join(f"`--{k.replace('_','-')}` {v}" for k,v in spec["auxiliary"].items())
    print(f"| {name} | {spec['parser'] or spec['type']} | {spec.get('recipe_version', '—')} "
          f"| {patterns} | {extra or '—'} | {spec['verification']} "
          f"| {spec['build']}. {spec['limitations']} |")
