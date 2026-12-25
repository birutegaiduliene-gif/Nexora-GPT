from nexora_tools.code_lab import inspect_python
from nexora_tools.mesh_engine import make_cube, validate_mesh

def test_code_inspection_does_not_execute():
    result = inspect_python("def hello():\n    return 'hi'\n")
    assert result["valid"] is True
    assert result["functions"][0]["name"] == "hello"

def test_code_inspection_reports_syntax_error():
    assert inspect_python("def broken(:")["valid"] is False

def test_cube_mesh_has_expected_topology():
    cube = make_cube(2)
    assert cube["vertices"] == 8
    assert cube["faces"] == 6
    assert "f 1 2 3 4" in cube["mesh"]

def test_mesh_validator_accepts_valid_mesh():
    result = validate_mesh([[0,0,0],[1,0,0],[0,1,0]], [[0,1,2]])
    assert result["valid"] is True

def test_mesh_validator_rejects_bad_index():
    result = validate_mesh([[0,0,0]], [[0,1,0]])
    assert result["valid"] is False
