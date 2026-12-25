"""Tiny original procedural mesh engine: create and validate a cube OBJ."""
def make_cube(size: float = 1.0):
    if not 0.01 <= size <= 1000:
        raise ValueError("size must be between 0.01 and 1000")
    h = size / 2
    vertices = [(-h,-h,-h),(h,-h,-h),(h,h,-h),(-h,h,-h),
                (-h,-h,h),(h,-h,h),(h,h,h),(-h,h,h)]
    faces = [(1,2,3,4),(5,8,7,6),(1,5,6,2),(2,6,7,3),(3,7,8,4),(5,1,4,8)]
    obj = ["# Nexora Mesh Engine - procedural cube"]
    obj += [f"v {x:.6f} {y:.6f} {z:.6f}" for x,y,z in vertices]
    obj += ["f " + " ".join(map(str, face)) for face in faces]
    return {"format": "obj", "vertices": len(vertices), "faces": len(faces),
            "size": size, "mesh": "\n".join(obj) + "\n"}

def validate_mesh(vertices, faces):
    if not isinstance(vertices, list) or not isinstance(faces, list):
        raise ValueError("vertices and faces must be arrays")
    if len(vertices) > 100000 or len(faces) > 100000:
        raise ValueError("Mesh exceeds the 100,000 element safety limit.")
    errors = []
    for i, vertex in enumerate(vertices):
        if not isinstance(vertex, list) or len(vertex) != 3 or not all(isinstance(v, (int,float)) for v in vertex):
            errors.append(f"Vertex {i} must contain three numeric coordinates.")
    for i, face in enumerate(faces):
        if not isinstance(face, list) or len(face) < 3:
            errors.append(f"Face {i} must contain at least three vertex indices.")
        elif any(not isinstance(n, int) or n < 0 or n >= len(vertices) for n in face):
            errors.append(f"Face {i} contains an invalid zero-based vertex index.")
    return {"valid": not errors, "vertex_count": len(vertices), "face_count": len(faces), "errors": errors[:100]}
