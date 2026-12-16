"""Outils de vérification : exécution Python isolée (T9) et contrôle symbolique SymPy (T7).

ATTENTION : le sandbox applique une isolation de BASE (processus séparé, mode isolé -I, dossier temporaire,
environnement vide, limites CPU/mémoire POSIX, liste noire d'imports). Il ne remplace PAS un conteneur :
en production, exécuter ce module dans Docker sans réseau, utilisateur non privilégié, système de fichiers en lecture seule.
"""
from __future__ import annotations

import ast
import importlib.util
import os
import re
import subprocess
import sys
import tempfile

BANNED_IMPORTS = {"subprocess", "socket", "shutil", "ctypes", "requests", "urllib", "http", "ftplib",
                  "smtplib", "multiprocessing", "pty", "signal", "webbrowser", "importlib"}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint"}
MAX_CODE_CHARS = 8000


def _scan(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in BANNED_IMPORTS:
                    return f"import interdit : {a.name}"
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in BANNED_IMPORTS:
            return f"import interdit : {node.module}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            return f"appel interdit : {node.func.id}()"
        elif isinstance(node, ast.Attribute) and node.attr in ("system", "popen", "__subclasses__", "__globals__"):
            return f"attribut interdit : .{node.attr}"
    return None


def _limits():                                   # exécuté dans le processus fils (POSIX)
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))


def execute_python(code: str, timeout: int = 10, max_output: int = 4000) -> dict:
    if len(code) > MAX_CODE_CHARS:
        return {"ok": False, "blocked": f"code trop long (> {MAX_CODE_CHARS} caractères)"}
    reason = _scan(code)
    if reason:
        return {"ok": False, "blocked": reason}
    timeout = max(1, min(int(timeout), 30))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "snippet.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            p = subprocess.run([sys.executable, "-I", path], cwd=tmp, capture_output=True, text=True,
                               timeout=timeout, env={"PATH": os.defpath, "PYTHONHASHSEED": "0"},
                               preexec_fn=_limits if os.name == "posix" else None)
        except subprocess.TimeoutExpired:
            return {"ok": False, "timed_out": True, "stdout": "", "stderr": f"Délai de {timeout}s dépassé"}
    return {"ok": p.returncode == 0, "returncode": p.returncode, "timed_out": False,
            "stdout": p.stdout[:max_output], "stderr": p.stderr[-max_output:]}


def verify_code_block(code: str, timeout: int = 10) -> dict:
    """Vérifie un exemple de fiche : exécuté seulement si toutes ses dépendances sont installées.
    Les extraits sans donnée (fonctions seules) sont contrôlés par la syntaxe uniquement si non exécutables."""
    mods = {n.names[0].name.split(".")[0] if isinstance(n, ast.Import) else (n.module or "").split(".")[0]
            for n in ast.walk(ast.parse(code)) if isinstance(n, (ast.Import, ast.ImportFrom))}
    missing = sorted(m for m in mods if m and m not in sys.stdlib_module_names and importlib.util.find_spec(m) is None)
    if missing:
        return {"verified": None, "reason": "dépendances absentes : " + ", ".join(missing)}
    res = execute_python(code, timeout)
    if res.get("blocked"):
        return {"verified": None, "reason": res["blocked"]}
    err = res.get("stderr", "")
    if not res["ok"] and re.search(r"NameError: name '(X|y|X_train|y_train|batch|real|G|D|d_z|llm|retriever|tool_call|tools)", err):
        return {"verified": None, "reason": "extrait illustratif (variables externes non définies)"}
    return {"verified": res["ok"], "stdout": res.get("stdout", "")[:500], "stderr": err[-500:] if not res["ok"] else ""}


# ----------------------------------------------------------------------------- SymPy
_ALLOWED_FUNCS = {"exp", "log", "ln", "sin", "cos", "tan", "sqrt", "Abs", "tanh"}
_SAFE = re.compile(r"^[0-9A-Za-z_+\-*/^().,\s]*$")


def _parse(expr: str):
    import sympy
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, convert_xor, implicit_multiplication_application
    if len(expr) > 300 or not _SAFE.match(expr) or "__" in expr or re.search(r"[A-Za-z_]\.|\.[A-Za-z_]", expr):
        raise ValueError("Expression refusée (caractères ou longueur non autorisés)")
    for name in re.findall(r"[A-Za-z_][A-Za-z_0-9]*", expr):
        if len(name) > 1 and name not in _ALLOWED_FUNCS and name not in ("pi", "E"):
            # noms de variables à plusieurs lettres autorisés seulement s'ils sont de simples symboles
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,9}", name):
                raise ValueError(f"Nom refusé : {name}")
    local = {"exp": sympy.exp, "log": sympy.log, "ln": sympy.log, "sin": sympy.sin, "cos": sympy.cos,
             "tan": sympy.tan, "tanh": sympy.tanh, "sqrt": sympy.sqrt, "Abs": sympy.Abs, "pi": sympy.pi, "E": sympy.E}
    return parse_expr(expr, local_dict=local, global_dict={"Symbol": sympy.Symbol, "Integer": sympy.Integer,
                      "Float": sympy.Float, "Rational": sympy.Rational},
                      transformations=standard_transformations + (convert_xor,))


def check_math(expr_a: str, expr_b: str) -> dict:
    """Teste l'équivalence symbolique de deux expressions (ex. dérivée de la sigmoïde)."""
    import sympy
    a, b = _parse(expr_a), _parse(expr_b)
    diff = sympy.simplify(a - b)
    return {"equivalent": bool(diff == 0), "difference": str(diff)}


def derive(expr: str, var: str = "x") -> dict:
    import sympy
    if not re.fullmatch(r"[A-Za-z]", var):
        raise ValueError("variable invalide")
    d = sympy.diff(_parse(expr), sympy.Symbol(var))
    return {"expression": expr, "derivative": str(sympy.simplify(d))}
