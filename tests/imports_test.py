import ast
import importlib
import logging
import os
import re
import traceback
from pathlib import Path

logger = logging.getLogger(__name__)


def test_imports() -> None:
    root_dir = "crosslingual_lexical_expansion"
    excluded_imports = {"tomllib", "pip._vendor"}
    check_imports(root_dir=root_dir, excluded_imports=excluded_imports)


def check_imports(root_dir: str, excluded_imports: set[str]) -> None:
    logger.info("imports that will not be checked: %s", sorted(excluded_imports))

    imported_modules, imported_from = get_all_imports(root_dir, excluded_imports=excluded_imports)
    logger.info("imports found: %s", sorted(imported_modules))
    logger.info("imports_from found: %s", sorted(imported_from))

    found_missing = False
    for module_name in imported_modules:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError:
            found_missing = True
            logger.error(
                "cannot exec 'import %s', edit requirements.txt or fix the code",
                module_name,
            )

    for module_name, attribute_name in imported_from:
        try:
            module = importlib.import_module(f"{module_name}")
            if attribute_name != "*":
                getattr(module, attribute_name)
            else:
                logger.warning("detected not recommended 'from %s import *'", module_name)
        except ModuleNotFoundError:
            found_missing = True
            logger.error(
                "cannot exec 'import %s', needed for 'from %s import %s'",
                module_name,
                module_name,
                attribute_name,
            )
        except AttributeError:
            try:
                importlib.import_module(f"{module_name}.{attribute_name}")
            except ModuleNotFoundError:
                found_missing = True
                logger.error(
                    "cannot exec 'from %s import %s', " + "edit requirements.txt or fix the code",
                    module_name,
                    attribute_name,
                )

    assert not found_missing


# adapted from https://github.com/bndr/pipreqs
def get_all_imports(  # noqa: C901
    path: str,
    encoding: str | None = None,
    extra_ignore_dirs: list[str] | None = None,
    follow_links: bool = True,
    excluded_imports: set[str] | None = None,
) -> tuple[set[str], set[tuple[str, str]]]:
    imports = set()
    imports_from = set()
    ignore_errors = False
    ignore_dirs = ["__pycache__", "env", "venv"]
    if excluded_imports is None:
        excluded_imports = set()

    if extra_ignore_dirs:
        ignore_dirs_parsed = []
        for e in extra_ignore_dirs:
            ignore_dirs_parsed.append(os.path.basename(os.path.realpath(e)))
        ignore_dirs.extend(ignore_dirs_parsed)

    walk = os.walk(path, followlinks=follow_links)
    for root, dirs, files in walk:
        dirs[:] = [d for d in dirs if d not in ignore_dirs and not d.startswith(".")]

        files = [fn for fn in files if Path(fn).suffix == ".py"]

        parent_module = ".".join(Path(root).parts)

        if is_excluded(parent_module, excluded_imports):
            continue

        for file_name in files:
            if is_excluded(f"{parent_module}.{file_name.removesuffix('.py')}", excluded_imports):
                continue

            file_name = os.path.join(root, file_name)
            with open(file_name, "r", encoding=encoding) as f:
                contents = f.read()

            try:
                tree = ast.parse(contents)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for subnode in node.names:
                            if is_excluded(subnode.name, excluded_imports):
                                continue
                            imports.add(subnode.name)
                    elif isinstance(node, ast.ImportFrom):
                        if node.level == 1:  # relative import
                            if node.module is not None:  # e.g. "from .x import y"
                                module = f"{parent_module}.{node.module}"
                            else:  # e.g. "from . import y"
                                module = parent_module
                        else:  # e.g "from x import y"
                            module = node.module

                        if is_excluded(module, excluded_imports):
                            continue
                        imports.add(module)

                        for subnode in node.names:
                            if is_excluded(f"{module}.{subnode.name}", excluded_imports):
                                continue
                            imports_from.add((module, subnode.name))

            except Exception as exc:
                if ignore_errors:
                    traceback.print_exc()
                    logger.warning("Failed on file: %s", file_name)
                else:
                    logger.error("Failed on file: %s", file_name)
                    raise exc

    imports = set(imports)
    imports_from = set(imports_from)
    return imports, imports_from


def is_excluded(module: str, excluded: set[str]) -> bool:
    for exclude in excluded:
        escaped_exclude = re.escape(exclude)
        if re.match(rf"^{escaped_exclude}(\.|$)", module):
            return True
    return False
