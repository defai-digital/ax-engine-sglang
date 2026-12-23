#!/usr/bin/env python3
"""Check the plugin's integration points against SGLang source, without importing SGLang or a GPU.

    python -m pip download --no-deps --only-binary :all: --platform manylinux_2_34_x86_64 \
        --python-version 3.12 -d sglang-wheel sglang==1.0.1
    python scripts/check_sglang_anchors.py sglang-wheel/sglang-*.whl

The argument is a wheel or a directory that holds the `sglang` package.

1. every `sglang` module and name the plugin imports exists;
2. every attribute the plugin reads from an imported SGLang class or module is defined there;
3. every `rebuild_function` edit matches its upstream source as often as it expects, and compiles;
4. runtime attribute names and keywords to upstream calls exist somewhere in source or in the
   external API allow list;
5. the tree worker and the EAGLE sampling filter generate and compile.

The runtime-name check does not infer the type of the receiver.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import importlib
import os
from pathlib import Path
import re
import sys
import tempfile
import textwrap
import types
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "ax-engine-sglang" / "ax_engine_sglang"

# External APIs used on runtime objects or as keyword arguments, where AST alone cannot find
# their definitions. Keep this independent of which tensor libraries are installed.
EXTERNAL_NAMES = {
    # Standard-library keyword arguments and the fields of __future__ feature records.
    "compiler_flag", "epilog", "prog", "separators",
    # PyTorch Tensor, CUDA graphs and dtypes.
    "CUDAGraph", "abs", "amax", "arange", "argsort", "bfloat16", "bool", "capture_begin",
    "cat", "clamp", "clamp_min", "empty_like", "eye", "fill_", "float16", "float32",
    "float8_e4m3fn", "from_numpy", "full_like", "ge", "graph_pool_handle", "gt",
    "index_select", "int16", "int32", "int64", "is_contiguous", "is_current_stream_capturing",
    "is_floating_point", "long", "manual_seed", "masked_fill", "masked_fill_", "mem_get_info",
    "nan_to_num", "new_empty", "new_full", "new_zeros", "no_grad", "ones", "ones_like",
    "repeat_interleave", "scatter_", "scatter_add_", "set_state", "sigmoid", "squeeze",
    "stable", "sum", "triu", "uint32", "uint8", "uniform_", "unsqueeze", "zeros_like",
    # Triton language and decorators.
    "debug_barrier", "do_not_specialize", "dot", "element_ty", "float8e4nv",
    "fma", "inline_asm_elementwise", "input_precision", "is_pure",
    "pointer_type", "program_id", "rsqrt", "static_assert", "static_range", "tie_break_left", "trans",
    # NumPy, FlashInfer and Humming.
    "asarray", "ascontiguousarray", "astype", "bitorder", "concatenate",
    "newbyteorder", "packbits", "searchsorted", "tobytes",
    "_cached_module", "_custom_mask_buf", "_mask_indptr_buf", "_paged_kv_indices_buf",
    "get_default_generators", "get_seed_and_offset", "is_cuda_graph_enabled", "output_state", "use_tensor_cores",
    "paged_kv_indices_buffer", "paged_kv_indptr_buffer", "paged_kv_last_page_len_buffer",
    "to_humming_schema",
}
# Definitions in generated source and in APIs that add fields dynamically.
PLUGIN_NAMES = {
    "ax_chain.py": {"DFlashTreeWorkerV2", "draft_graph"},
    "ax_dflash_kv_direct.py": {"write_prefix_kv"},
    "ax_dflash_draft_vocab.py": {"_radix_topk"},   # _topk(), called on the Qwen4 day-0 build only
    "fc1_branch64.py": {"fc1_logits"},
    "plugin.py": {"DFlashTreeWorkerV2"},
    "worker_gen.py": {"stock"},
}
# Names of the Qwen4 day-0 build, whose source this check does not see. Allowed only in code that a
# test of `day0` guards, so that a read on SGLang 1.0.1 is still reported.
DAY0_NAMES = {"enable_pdmux", "is_all_greedy", "is_any_greedy", "need_min_p_sampling", "need_top_k_sampling",
              "need_top_p_sampling"}
# rebuild_function targets passed as a parameter: (file, expression) -> (SGLang module, class or None)
PARAMETERS = {
    ("ax_qwen4_stable_hc.py", "hc_type"): ("sglang.srt.layers.hyperconnection", "GatedResidual"),
    ("ax_thor_bf16.py", "ops"): ("sglang.srt.batch_invariant_ops.batch_invariant_ops", None),
}


def implies_day0(test, value):
    """Whether `test` being `value` means the day-0 build runs."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return implies_day0(test.operand, not value)
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And if value else ast.Or):
        return any(implies_day0(item, value) for item in test.values)
    return isinstance(test, ast.Name) and test.id == "day0" and value


def day0_nodes(tree):
    """ids of the nodes that only the day-0 build evaluates."""
    guarded = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)):
            for branch, value in ((node.body, True), (node.orelse, False)):
                if implies_day0(node.test, value):
                    guarded += branch if isinstance(branch, list) else [branch]
        elif isinstance(node, ast.BoolOp):
            value = isinstance(node.op, ast.And)   # a later operand runs when the earlier ones are `value`
            for i, item in enumerate(node.values):
                if implies_day0(item, value):
                    guarded += node.values[i + 1:]
                    break
    return {id(child) for node in guarded for child in ast.walk(node)}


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


def defined_names(trees):
    """Index members and parameters separately. A parameter is not an attribute."""
    members, keywords = set(), set()
    for path, tree in trees:
        members.add(path.stem)
        members.update(bound_names(tree.body))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                members.update(bound_names(node.body))
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                members.add(node.attr)
            elif isinstance(node, ast.arg):
                keywords.add(node.arg)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if (node.func.id in ("setattr", "copy_or_rebind_param", "patch_attribute")
                            and len(node.args) >= 3 and isinstance(node.args[1], ast.Constant)
                            and isinstance(node.args[1].value, str)):
                        name = node.args[1].value
                        if node.func.id != "patch_attribute" or name.startswith("_ax_"):
                            members.add(name)
                    elif node.func.id == "SimpleNamespace":
                        members.update(kw.arg for kw in node.keywords if kw.arg is not None)
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                    dest = next((kw.value for kw in node.keywords if kw.arg == "dest"), None)
                    if dest is None and node.args:
                        dest = node.args[0]
                    if isinstance(dest, ast.Constant) and isinstance(dest.value, str):
                        members.add(dest.value.lstrip("-").replace("-", "_"))
    return members, keywords | members


def python_names():
    modules = ("argparse", "ast", "base64", "dataclasses", "hashlib", "inspect",
               "logging", "math", "os", "pathlib", "random", "re", "shlex", "sys",
               "time", "traceback", "__future__")
    from collections import deque
    from hashlib import sha256
    from importlib.metadata import Distribution
    from inspect import Parameter

    objects = (types.CodeType, types.FunctionType, os.stat_result, Parameter,
               argparse.ArgumentParser, Path, re.Pattern, type(sha256()), Distribution, deque)
    return set(dir(builtins)).union(
        *(dir(importlib.import_module(name)) for name in modules),
        *(dir(obj) for obj in objects),
        *(dir(obj) for obj in vars(builtins).values() if isinstance(obj, type)),
    )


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
    def __init__(self, sources, members, keywords):
        self.sources, self.errors, self.counts = sources, [], {"imports": 0, "attributes": 0, "edits": 0}
        external = EXTERNAL_NAMES | python_names()
        self.members, self.keywords = members | external, keywords | external
        self.counts["runtime_names"] = 0

    def fail(self, path, node, message):
        self.errors.append(f"{path.name}:{node.lineno}: {message}")

    def file(self, path, tree):
        self.day0 = day0_nodes(tree)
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
            elif isinstance(node, ast.Call):
                self.call(path, node, names, constants)

    def imported(self, path, node):
        if isinstance(node, ast.Import):
            wanted = [(alias.name, None) for alias in node.names]
        elif node.level:
            return
        else:
            wanted = [(node.module, alias.name) for alias in node.names]
        for module, name in wanted:
            if module.split(".")[0] != "sglang":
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
        if owner is None:
            self.runtime_name(path, node, node.attr, self.members)
            return
        if node.attr.startswith(("_ax", "fc1_", "__")):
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

    def runtime_name(self, path, node, name, known):
        self.counts["runtime_names"] += 1
        if name in DAY0_NAMES and id(node) in self.day0:
            return
        if name not in known and name not in PLUGIN_NAMES.get(path.name, ()):
            self.fail(path, node, f"undefined runtime name {name!r}")

    def call(self, path, node, names, constants):
        if isinstance(node.func, ast.Name):
            if node.func.id in self.rebuilders:
                self.rebuild(path, node, names, constants)
            if node.func.id in ("getattr", "hasattr", "patch_attribute") and len(node.args) >= 2:
                try:
                    name = literal(node.args[1], constants)
                except (KeyError, TypeError):
                    pass
                else:
                    if isinstance(name, str):
                        self.runtime_name(path, node, name, self.members)
        if isinstance(node.func, ast.Attribute) or self.resolve(node.func, names) is not None:
            for keyword in node.keywords:
                if keyword.arg is not None:
                    self.runtime_name(path, keyword, keyword.arg, self.keywords)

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
    plugin = [(path, ast.parse(path.read_text())) for path in sorted(package.glob("*.py"))]
    upstream = ((path, ast.parse(path.read_text())) for path in (root / "sglang").rglob("*.py"))
    members, keywords = defined_names(upstream)
    local_members, local_keywords = defined_names(plugin)
    checker = Checker(Sources(root), members | local_members, keywords | local_keywords)
    for path, tree in plugin:
        checker.file(path, tree)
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
        def tree_accept_source():
            accept = sources.definition(module, "_tree_accept")
            if accept is None:
                raise RuntimeError(f"{module} has no _tree_accept")
            return function_source(sources.path(accept[0]).read_text(), accept[1])

        patched = ax_eagle_sampling._patched_source(source, tree_accept_source=tree_accept_source)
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
    print(f"checked {counts['imports']} imports, {counts['attributes']} attributes, {counts['edits']} source edits, "
          f"{counts['runtime_names']} runtime names and the generated code: {len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
