"""view.py: product-like pictures of a mesh (vtk, offscreen): one glossy colour, soft lights, ambient occlusion."""
import numpy as np
import vtk
from vtk.util import numpy_support as ns

LIME = (0.84, 0.96, 0.27)


def picture(v, f, n, path, az=-60, el=18, size=(1200, 700), focus=None, zoom=1.0, colour=LIME, colours=None, ao=True, fov=28):
    poly = vtk.vtkPolyData()
    pts = vtk.vtkPoints(); pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(v, np.float32), deep=True)); poly.SetPoints(pts)
    cells = vtk.vtkCellArray()
    cells.SetCells(len(f), ns.numpy_to_vtkIdTypeArray(np.column_stack([np.full(len(f), 3), f]).astype(np.int64).ravel(), deep=True))
    poly.SetPolys(cells)
    poly.GetPointData().SetNormals(ns.numpy_to_vtk(np.ascontiguousarray(n, np.float32), deep=True))
    if colours is not None:
        poly.GetPointData().SetScalars(ns.numpy_to_vtk(np.ascontiguousarray(colours, np.uint8), deep=True))
    m = vtk.vtkPolyDataMapper(); m.SetInputData(poly)
    if colours is None:
        m.ScalarVisibilityOff()
    a = vtk.vtkActor(); a.SetMapper(m)
    p = a.GetProperty(); p.SetColor(*colour); p.SetInterpolationToPhong()
    p.SetAmbient(0.30); p.SetDiffuse(0.72); p.SetSpecular(0.10); p.SetSpecularPower(18)
    ren = vtk.vtkRenderer(); ren.SetBackground(0.045, 0.045, 0.05); ren.AddActor(a)
    lo, hi = (v.min(0), v.max(0)) if focus is None else (np.array(focus[:3], float), np.array(focus[3:], float))
    mid, far = (lo + hi) / 2, 2.0 * np.linalg.norm(hi - lo) / zoom * np.tan(np.radians(14)) / np.tan(np.radians(fov / 2))
    A, E = np.radians(az), np.radians(el)
    d = np.array([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)])
    cam = ren.GetActiveCamera(); cam.SetFocalPoint(*mid); cam.SetPosition(*(mid + far * d)); cam.SetViewUp(0, 0, 1); cam.SetViewAngle(fov)
    ren.RemoveAllLights(); ren.AutomaticLightCreationOff()
    right = np.cross([0, 0, 1], d); right /= np.linalg.norm(right); up = np.cross(d, right)
    for w, c in ((-0.45 * right + 0.95 * up + 1.0 * d, 0.80), (1.0 * right + 0.15 * up + 0.9 * d, 0.20), (-1.0 * right - 0.1 * up + 0.8 * d, 0.26)):
        L = vtk.vtkLight(); L.SetLightTypeToSceneLight(); L.SetPosition(*(mid + far * w)); L.SetFocalPoint(*mid); L.SetIntensity(c); ren.AddLight(L)
    ssao = vtk.vtkSSAOPass(); ssao.SetRadius(0.06 * np.linalg.norm(hi - lo)); ssao.SetBias(0.004 * np.linalg.norm(hi - lo)); ssao.SetKernelSize(192); ssao.BlurOn()
    ssao.SetDelegatePass(vtk.vtkRenderStepsPass()); ao and ren.SetPass(ssao)
    win = vtk.vtkRenderWindow(); win.SetOffScreenRendering(1); win.SetMultiSamples(0); win.SetSize(2 * size[0], 2 * size[1]); win.AddRenderer(ren)
    ren.ResetCameraClippingRange(); win.Render()
    g = vtk.vtkWindowToImageFilter(); g.SetInput(win); g.ReadFrontBufferOff(); g.Update()
    from PIL import Image
    im = g.GetOutput(); w, h, _ = im.GetDimensions()
    arr = ns.vtk_to_numpy(im.GetPointData().GetScalars()).reshape(h, w, -1)[::-1, :, :3]
    Image.fromarray(arr).resize(size, Image.LANCZOS).save(path)


def surface(values, lo, voxel):
    """(vertices, triangles, normals) of values < 0 (numpy), the normals off the values themselves."""
    from skimage import measure
    from scipy import ndimage
    v, f, _, _ = measure.marching_cubes(values, 0.0)
    n = np.stack([ndimage.map_coordinates(np.gradient(values, axis=k), v.T, order=1) for k in range(3)], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return (v * voxel + lo).astype(np.float32), f.astype(np.int32), n.astype(np.float32)
