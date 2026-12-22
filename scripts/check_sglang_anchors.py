#!/usr/bin/env python3
"""Check the plugin's integration points against SGLang source, without importing SGLang or a GPU.

    python -m pip download --no-deps --only-binary :all: --platform manylinux_2_34_x86_64 \
        --python-version 3.12 -d sglang-wheel sglang==1.0.0
    python scripts/check_sglang_anchors.py sglang-wheel/sglang-*.whl

The argument is a wheel or a directory that holds the `sglang` package. Four checks:

1. every `sglang` module and name the plugin imports exists;
2. every attribute the plugin reads from an imported SGLang class or module is defined there;
3. every `rebuild_function` edit matches its upstream source as often as it expects, and compiles;
4. the tree worker and the EAGLE sampling filter generate and compile.

An attribute of a runtime object (`backend.req_to_token_pool.x`) has no static type and is not
checked: only a server start on a GPU covers those.
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import sys
import tempfile
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "ax-engine-sglang" / "ax_engine_sglang"

# Imports that only the Qwen4 day-0 SGLang build has. The plugin tests for them before use.
OTHER_BUILD = {("sglang.srt.configs.qwen4_exp", "Qwen4MoeConfig")}
# rebuild_function targets passed as a parameter: (file, expression) -> (SGLang module, class or None)
PARAMETERS = {
    ("ax_qwen4_stable_hc.py", "hc_type"): ("sglang.srt.layers.hyperconnection", "GatedResidual"),
    ("ax_thor_bf16.py", "ops"): ("sglang.srt.batch_invariant_ops.batch_invariant_ops", None),
}


class Sources:
    """Top-level names and class members of SGLang modules, read from source."""

    def __init__(self, root: Path):
        self.root, self._trees = root, {}

    def path(self, module):
        base = self.root.joinpath(*module.split("."))
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            if path.is_file():
                return path
        return None

    def exists(self, module):
        return self.path(module) is not None or self.root.joinpath(*module.split(".")).is_dir()

    def tree(self, module):
        if module not in self._trees:
            path = self.path(module)
            self._trees[module] = None if path is None else ast.parse(path.read_text())
        return self._trees[module]

    def names(self, module):
        """Names bound at module level. None when a star import or __getattr__ hides some."""
        tree = self.tree(module)
        if tree is None:
            return set()
        found = bound_names(tree.body)
        return None if "*" in found or "__getattr__" in found else found

    def has(self, module, name):
        names = self.names(module)
        return names is None or name in names or self.exists(f"{module}.{name}")

    def definition(self, module, name, seen=()):
        """(module, node) of a class or function, following re-exports."""
        if (module, name) in seen or self.tree(module) is None:
            return None
        for node in statements(self.tree(module).body):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return module, node
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if (alias.asname or alias.name) == name:
                        return self.definition(self.absolute(module, node), alias.name, (*seen, (module, name)))
        return None

    def absolute(self, module, node):
        if not node.level:
            return node.module
        parts = module.split(".")
        package = parts if self.path(module).name == "__init__.py" else parts[:-1]
        package = package[:len(package) - node.level + 1]
        return ".".join([*package, *([node.module] if node.module else [])])

    def member(self, module, cls, name):
        """The class member's node, True when a base outside SGLang could define it, or None."""
        found = self.definition(module, cls)
        if found is None:
            return True
        module, node = found
        if not isinstance(node, ast.ClassDef):
            return True
        for item in statements(node.body):
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and item.name == name:
                return item
        if name in bound_names(node.body):
            return True
        for base in node.bases:
            if isinstance(base, ast.Name) and base.id in ("object", "ABC"):
                continue
            if not isinstance(base, ast.Name) or self.definition(module, base.id) is None:
                return True
            inherited = self.member(module, base.id, name)
            if inherited is not None:
                return inherited
        return None


def statements(body):
    """Statements of a module or class body, including those under if, try and with."""
    for node in body:
        yield node
        for field in ("body", "orelse", "finalbody"):
            if isinstance(node, (ast.If, ast.Try, ast.With)):
                yield from statements(getattr(node, field, ()))
        for handler in getattr(node, "handlers", ()):
            yield from statements(handler.body)


def bound_names(body):
    found = set()
    for node in statements(body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            found.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.For)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            found.update(item.id for target in targets for item in ast.walk(target) if isinstance(item, ast.Name))
    return found


def literal(node, constants):
    """Value of a string, number, tuple, list or f-string over module constants."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return constants[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(literal(item, constants) for item in node.elts)
    if isinstance(node, ast.JoinedStr):
        return "".join(str(literal(item.value if isinstance(item, ast.FormattedValue) else item, constants))
                       for item in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return literal(node.left, constants) + literal(node.right, constants)
    raise KeyError(ast.unparse(node))


def constants_of(scope, inherited=()):
    constants = dict(inherited)
    for node in scope.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = literal(node.value, constants)
            except KeyError:
                pass
    return constants


def imports_of(scope, inherited):
    """Local name -> (SGLang module, name or None for the module itself) in one function or module."""
    found = dict(inherited)
    for node in own_nodes(scope):
        if isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] == "sglang":
            for alias in node.names:
                found[alias.asname or alias.name] = node.module, alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "sglang":
                    found[alias.asname or "sglang"] = alias.name if alias.asname else "sglang", None
    return found


def own_nodes(scope):
    """Nodes of a scope, without those of nested functions."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.extend(ast.iter_child_nodes(node))


class Checker:
    def __init__(self, sources):
        self.sources, self.errors, self.counts = sources, [], {"imports": 0, "attributes": 0, "edits": 0}

    def fail(self, path, node, message):
        self.errors.append(f"{path.name}:{node.lineno}: {message}")

    def file(self, path):
        tree = ast.parse(path.read_text())
        self.scope(path, tree, {}, {})

    def scope(self, path, scope, inherited, constants):
        names, constants = imports_of(scope, inherited), constants_of(scope, constants)
        if isinstance(scope, ast.Module):
            self.rebuilders = {"rebuild_function"} | {   # NAME = partial(rebuild_function, ...)
                target.id for node in scope.body if isinstance(node, ast.Assign)
                and ast.unparse(node.value).startswith("partial(rebuild_function,")
                for target in node.targets if isinstance(target, ast.Name)}
        for node in own_nodes(scope):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                arguments = {arg.arg for arg in ast.walk(node.args) if isinstance(arg, ast.arg)}
                self.scope(path, node, {k: v for k, v in names.items() if k not in arguments}, constants)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                self.imported(path, node)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                self.attribute(path, node, names)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in self.rebuilders:
                self.rebuild(path, node, names, constants)

    def imported(self, path, node):
        if isinstance(node, ast.Import):
            wanted = [(alias.name, None) for alias in node.names]
        elif node.level:
            return
        else:
            wanted = [(node.module, alias.name) for alias in node.names]
        for module, name in wanted:
            if module.split(".")[0] != "sglang" or (module, name) in OTHER_BUILD:
                continue
            self.counts["imports"] += 1
            if not self.sources.exists(module):
                self.fail(path, node, f"module {module} does not exist")
            elif name is not None and not self.sources.has(module, name):
                self.fail(path, node, f"{module} has no {name}")

    def resolve(self, node, names):
        """(module, class or None) an expression names, or None."""
        if isinstance(node, ast.Name) and node.id in names:
            module, name = names[node.id]
        elif isinstance(node, ast.Attribute):
            base = self.resolve(node.value, names)
            if base is None or base[1] is not None:
                return None
            module, name = base[0], node.attr
        else:
            return None
        if name is not None and self.sources.exists(f"{module}.{name}"):
            return f"{module}.{name}", None
        return module, name

    def attribute(self, path, node, names):
        owner = self.resolve(node.value, names)
        if owner is None or node.attr.startswith(("_ax", "fc1_", "__")):
            return
        module, cls = owner
        if cls is None:
            if self.sources.tree(module) is not None:
                self.counts["attributes"] += 1
                if not self.sources.has(module, node.attr):
                    self.fail(path, node, f"{module} has no {node.attr}")
        elif self.sources.has(module, cls):   # a missing import is reported once, at the import
            self.counts["attributes"] += 1
            if self.sources.member(module, cls, node.attr) is None:
                self.fail(path, node, f"{module}.{cls} has no {node.attr}")

    def rebuild(self, path, node, names, constants):
        owner = PARAMETERS.get((path.name, ast.unparse(node.args[0]))) or self.resolve(node.args[0], names)
        if owner is None:
            return self.fail(path, node, f"cannot resolve the target {ast.unparse(node.args[0])}")
        (module, cls), name = owner, literal(node.args[1], constants)
        label = ".".join(filter(None, (module, cls, name)))
        if cls is None:
            found = self.sources.definition(module, name)
        else:
            found = self.sources.definition(module, cls)
            found = found and (found[0], self.sources.member(module, cls, name))
        if found is None or not isinstance(found[1], (ast.FunctionDef, ast.AsyncFunctionDef)):
            return self.fail(path, node, f"{label} has no source to edit")
        source = function_source(self.sources.path(found[0]).read_text(), found[1])
        for old, new, count in literal(node.args[2], constants):
            self.counts["edits"] += 1
            matches = source.count(old)
            if matches != count:
                return self.fail(path, node, f"{label}: {matches} matches for {old!r}, expected {count}")
            source = source.replace(old, new)
        try:
            compile(source, label, "exec")
        except SyntaxError as error:
            self.fail(path, node, f"{label} does not compile after the edits: {error}")


def function_source(text, node):
    """What inspect.getsource returns, dedented as compat.rebuild_function does."""
    first = min([node.lineno, *(item.lineno for item in node.decorator_list)])
    return textwrap.dedent("".join(text.splitlines(keepends=True)[first - 1:node.end_lineno]))


def check(root: Path, package: Path = PACKAGE):
    """(errors, counts) of the plugin in `package` against the SGLang tree under `root`."""
    checker = Checker(Sources(root))
    for path in sorted(package.glob("*.py")):
        checker.file(path)
    return checker.errors, checker.counts


def check_generated(root: Path):
    sys.path.insert(0, str(PACKAGE.parent))
    from ax_engine_sglang import ax_eagle_sampling, worker_gen

    errors = []
    stock = root.joinpath(*worker_gen.STOCK.split(".")).with_suffix(".py")
    try:
        compile(worker_gen.generate(stock), "<tree worker>", "exec")
    except (OSError, RuntimeError, SyntaxError) as error:
        errors.append(f"worker_gen.py: {error}")
    module, name = "sglang.srt.speculative.eagle_utils", "eagle_sample"
    sources = Sources(root)
    found = sources.definition(module, name)
    if found is None:
        return [*errors, f"ax_eagle_sampling.py: {module} has no {name}"]
    try:
        source = function_source(sources.path(found[0]).read_text(), found[1])
        patched = ax_eagle_sampling._patched_source(source)
        if patched is not None:   # None: this SGLang filters jointly itself
            compile(patched, name, "exec")
    except (RuntimeError, SyntaxError) as error:
        errors.append(f"ax_eagle_sampling.py: {error}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sglang", type=Path, help="SGLang wheel, or the directory holding the sglang package")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        root = args.sglang
        if root.is_file():
            with zipfile.ZipFile(root) as wheel:
                wheel.extractall(directory, [name for name in wheel.namelist() if re.match(r"sglang/.*\.py$", name)])
            root = Path(directory)
        if not (root / "sglang").is_dir():
            parser.error(f"no sglang package in {args.sglang}")
        errors, counts = check(root)
        errors += check_generated(root)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    print(f"checked {counts['imports']} imports, {counts['attributes']} attributes, {counts['edits']} source edits "
          f"and the generated code: {len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
