"""LEAP 71's PicoGK geometry kernel (OpenVDB voxels, Apache-2.0; https://github.com/leap71/PicoGK), its Windows runtime
(picogk.26.dll and tbb12.dll from the PicoGK 2.4.0 NuGet package, `tools/get_picogk.py`) called with ctypes.

Used by Topology Optimization's Members as bars, Joints PicoGK (`nodes_fea._bars`): closed meshes (straight-sided
bars and the convex nodes where they meet) and round beams (PicoGK's Lattice: a cone between two balls of their own
radii, Section round) made voxels, joined, every inside corner rounded by a radius (PicoGK's DoubleOffset: out by the
radius, then in, a closing) and turned into a triangle mesh again.

The runtime runs in a process of its own (this file run with -I): a fault in it ends that process, not the engine,
Stop ends it at once (an offset cannot be stopped from inside), and the memory of its voxels is given back when it
ends. Only numpy and ctypes are imported there."""
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

VERSION = "2.4.0"
RUNTIME = "picogk.26.dll"
FILES = (RUNTIME, "tbb12.dll")


class Missing(RuntimeError):
    """PicoGK's runtime is not installed (`tools/get_picogk.py`)."""


def folder():
    """Where the runtime's DLLs are: DESIGN_ENGINE_PICOGK, else %LOCALAPPDATA%\\DesignEngine\\picogk."""
    given = os.environ.get("DESIGN_ENGINE_PICOGK")
    if given:
        return given
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "DesignEngine", "picogk")


def available():
    return all(os.path.isfile(os.path.join(folder(), name)) for name in FILES)


def closed_mesh(meshes, voxel, radius, cancel=None, beams=None):
    """The union of closed triangle meshes [(vertices (n, 3), triangles (m, 3)), ...] and of round `beams` ((k, 8):
    end a, end b, radius at a, radius at b; round ends) as PicoGK voxels `voxel` mm apart, its inside corners rounded
    by `radius` mm (a closing; 0: none), back as (vertices float64, triangles int64) of a closed mesh. `cancel()` is
    called while it runs and may raise to stop it (the process is ended)."""
    if not available():
        raise Missing(f"PicoGK's runtime is not installed in {folder()}: run python tools/get_picogk.py (it downloads "
                      f"LEAP 71's PicoGK {VERSION} from nuget.org, 10 MB)")
    work = tempfile.mkdtemp(prefix="picogk-")
    job, out, log = (os.path.join(work, name) for name in ("job.npz", "out.npz", "log.txt"))
    try:
        arrays = {"voxel": np.float64(voxel), "radius": np.float64(radius), "count": np.int64(len(meshes)),
                  "beams": np.ascontiguousarray(np.reshape([] if beams is None else beams, (-1, 8)), dtype=np.float64)}
        for i, (v, t) in enumerate(meshes):
            arrays[f"v{i}"] = np.ascontiguousarray(v, dtype=np.float64)
            arrays[f"t{i}"] = np.ascontiguousarray(t, dtype=np.int64)
        np.savez(job, **arrays)
        # (numpy commits ~23 MB per BLAS thread at import, never used here)
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
               "DESIGN_ENGINE_PICOGK": folder()}
        with open(log, "w", encoding="utf-8") as sink:
            proc = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), job, out], stdout=sink,
                                    stderr=subprocess.STDOUT, env=env,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                while proc.poll() is None:
                    if cancel is not None:
                        cancel()
                    time.sleep(0.05)
            except BaseException:
                proc.kill()
                proc.wait()
                raise
        if proc.returncode != 0 or not os.path.isfile(out):
            with open(log, encoding="utf-8", errors="replace") as f:
                said = [line.strip() for line in f.read().splitlines() if line.strip()]
            raise RuntimeError(f"PicoGK failed (exit code {proc.returncode})" + (f": {said[-1]}" if said else ""))
        with np.load(out) as z:
            return np.array(z["v"], dtype=np.float64), np.array(z["t"], dtype=np.int64)
    finally:
        for name in (job, out, log):
            try:
                os.remove(name)
            except OSError:
                pass
        try:
            os.rmdir(work)
        except OSError:
            pass


# --- the runtime, in its own process -----------------------------------------------------------------------------
def _runtime():
    import ctypes as C
    bin_ = folder()
    os.add_dll_directory(bin_)
    dll = C.CDLL(os.path.join(bin_, RUNTIME))

    class V3(C.Structure):
        _fields_ = [("x", C.c_float), ("y", C.c_float), ("z", C.c_float)]

    class Tri(C.Structure):
        _fields_ = [("a", C.c_int), ("b", C.c_int), ("c", C.c_int)]

    H = C.c_void_p

    def f(name, res, *args):
        fn = getattr(dll, name)
        fn.restype, fn.argtypes = res, list(args)
        return fn
    P3, PT = C.POINTER(V3), C.POINTER(Tri)
    return C, V3, Tri, {
        "create": f("Library_hCreateInstance", H, C.c_float), "destroy": f("Library_DestroyInstance", None, H),
        "mesh": f("Mesh_hCreate", H, H), "mesh_of": f("Mesh_hCreateFromVoxels", H, H, H),
        "mesh_del": f("Mesh_Destroy", None, H, H), "add_v": f("Mesh_nAddVertex", C.c_int, H, H, P3),
        "add_t": f("Mesh_nAddTriangle", C.c_int, H, H, PT), "nv": f("Mesh_nVertexCount", C.c_int, H, H),
        "nt": f("Mesh_nTriangleCount", C.c_int, H, H), "get_v": f("Mesh_GetVertex", None, H, H, C.c_int, P3),
        "get_t": f("Mesh_GetTriangle", None, H, H, C.c_int, PT), "voxels": f("Voxels_hCreate", H, H),
        "vox_del": f("Voxels_Destroy", None, H, H), "add": f("Voxels_BoolAdd", None, H, H, H),
        "offset2": f("Voxels_DoubleOffset", None, H, H, C.c_float, C.c_float),
        "render": f("Voxels_RenderMesh", None, H, H, H), "lattice": f("Lattice_hCreate", H, H),
        "lattice_del": f("Lattice_Destroy", None, H, H), "beam": f("Lattice_AddBeam", None, H, H, P3, P3, C.c_float,
                                                                   C.c_float, C.c_bool),
        "render_lattice": f("Voxels_RenderLattice", None, H, H, H)}


def _main(job, out):
    C, V3, Tri, api = _runtime()
    with np.load(job) as z:
        voxel, radius, count = float(z["voxel"]), float(z["radius"]), int(z["count"])
        meshes = [(z[f"v{i}"], z[f"t{i}"]) for i in range(count)]
        beams = z["beams"] if "beams" in z.files else np.zeros((0, 8))
    lib = api["create"](voxel)
    total = api["voxels"](lib)
    for v, t in meshes:      # (each closed mesh on its own: overlapping shells in one mesh confuse its inside)
        m = api["mesh"](lib)
        for p in v:
            api["add_v"](lib, m, C.byref(V3(float(p[0]), float(p[1]), float(p[2]))))
        for a, b, c in t:
            api["add_t"](lib, m, C.byref(Tri(int(a), int(b), int(c))))
        one = api["voxels"](lib)
        api["render"](lib, one, m)
        api["mesh_del"](lib, m)
        api["add"](lib, total, one)
        api["vox_del"](lib, one)
    if len(beams):
        lattice = api["lattice"](lib)
        for x in beams:
            api["beam"](lib, lattice, C.byref(V3(*map(float, x[:3]))), C.byref(V3(*map(float, x[3:6]))), float(x[6]),
                        float(x[7]), True)
        one = api["voxels"](lib)
        api["render_lattice"](lib, one, lattice)
        api["lattice_del"](lib, lattice)
        api["add"](lib, total, one)
        api["vox_del"](lib, one)
    if radius > 0:
        api["offset2"](lib, total, radius, -radius)
    m = api["mesh_of"](lib, total)
    nv, nt = api["nv"](lib, m), api["nt"](lib, m)
    vertices, triangles = np.empty((nv, 3), dtype=np.float64), np.empty((nt, 3), dtype=np.int64)
    p, t = V3(), Tri()
    for i in range(nv):
        api["get_v"](lib, m, i, C.byref(p))
        vertices[i] = (p.x, p.y, p.z)
    for i in range(nt):
        api["get_t"](lib, m, i, C.byref(t))
        triangles[i] = (t.a, t.b, t.c)
    api["mesh_del"](lib, m)
    api["vox_del"](lib, total)
    api["destroy"](lib)
    np.savez(out, v=vertices, t=triangles)


if __name__ == "__main__":
    _main(sys.argv[1], sys.argv[2])
