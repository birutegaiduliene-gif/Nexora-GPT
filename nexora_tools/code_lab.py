"""Non-executing code inspection helpers for Nexora."""
import ast

def inspect_python(source: str):
    if len(source) > 50000:
        raise ValueError("Code sample is too large (maximum 50,000 characters).")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"valid": False, "error": f"{exc.msg} at line {exc.lineno}", "functions": [], "imports": []}
    functions, imports = [], []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            functions.append({"name": node.name, "kind": type(node).__name__, "line": node.lineno})
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    return {"valid": True, "functions": functions, "imports": sorted(set(imports)),
            "line_count": len(source.splitlines()),
            "note": "Static syntax inspection only. Nexora did not execute this code."}
