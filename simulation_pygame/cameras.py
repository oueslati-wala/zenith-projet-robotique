"""
EcoSort - detection des cameras : webcam du PC, ou telephone vu par Windows comme une camera
(Mobile connecte / Phone Link, DroidCam, Iriun, Camo...).

list_cameras() lit la liste DirectShow. OpenCV (CAP_DSHOW) numerote les cameras dans le meme ordre : Camera.index
s'utilise donc dans cv2.VideoCapture(index, cv2.CAP_DSHOW). Aucune dependance en plus (ctypes).
`python cameras.py` affiche les cameras detectees.
"""
import ctypes, os, uuid
from collections import namedtuple

try:
    import cv2
except ImportError:
    cv2 = None

Camera = namedtuple("Camera", "index name kind path")      # kind : "PC", "TEL" ou "VIRTUELLE"

PHONE_APPS = ("phone", "droidcam", "iriun", "ivcam", "epoccam", "camo")
WINDOWS_VIRTUAL_CAMERA = "vcamdevapi"                       # chemin des cameras creees par Mobile connecte


def camera_kind(name, path=""):
    name, path = name.lower(), path.lower()
    if WINDOWS_VIRTUAL_CAMERA in path or any(app in name for app in PHONE_APPS):
        return "TEL"
    return "VIRTUELLE" if "virtual" in name else "PC"


def list_cameras():
    """Cameras disponibles, sans les ouvrir. Si DirectShow est illisible : essai des numeros 0 a 3."""
    if os.name == "nt":
        try:
            return [Camera(i, n, camera_kind(n, p), p) for i, (n, p) in enumerate(_directshow_devices())]
        except OSError as exc:
            print("Liste DirectShow illisible, essai des numeros :", exc)
    return _probe_indexes()


def _probe_indexes(count=4):
    found = []
    for i in range(count if cv2 is not None else 0):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        if cap.isOpened():
            found.append(Camera(i, f"Camera {i}", "PC", ""))
        cap.release()
    return found


def is_blank(frame):
    """Vrai pour une image noire : objectif cache, ou ecran d'attente de Mobile connecte (petite icone blanche)."""
    return bool((frame[::8, ::8].max(axis=2) < 16).mean() > 0.9)


# ---------------- DirectShow (COM par ctypes) ----------------
class _Variant(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("reserved", ctypes.c_ushort * 3),
                ("value", ctypes.c_void_p), ("extra", ctypes.c_void_p)]


def _guid(text):
    return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


def _call(obj, slot, *args):
    """Appelle la methode numero `slot` d'un objet COM (arguments : pointeurs ou petits entiers)."""
    table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *[ctypes.c_void_p] * len(args))
    return proto(table[slot])(obj, *args)


def _release(obj):
    if obj:
        _call(obj, 2)                                       # IUnknown::Release


def _directshow_devices():
    """[(nom, chemin)] des entrees video DirectShow."""
    ole32, oleaut32 = ctypes.WinDLL("ole32"), ctypes.WinDLL("oleaut32")
    initialized = ole32.CoInitialize(None) in (0, 1)        # sinon COM tourne deja dans un autre mode
    dev_enum, monikers, devices = ctypes.c_void_p(), ctypes.c_void_p(), []
    try:
        hr = ole32.CoCreateInstance(_guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86"), None, 1,      # SystemDeviceEnum
                                    _guid("29840822-5B84-11D0-BD3B-00A0C911CE86"), ctypes.byref(dev_enum))
        if hr != 0:
            raise OSError(f"CoCreateInstance failed: {hr & 0xFFFFFFFF:#x}")
        hr = _call(dev_enum, 3, _guid("860BB310-5D01-11D0-BD3B-00A0C911CE86"), ctypes.byref(monikers), 0)
        if hr == 1:                                         # S_FALSE : aucune camera
            return []
        if hr != 0:
            raise OSError(f"CreateClassEnumerator failed: {hr & 0xFFFFFFFF:#x}")
        while True:
            moniker, bag = ctypes.c_void_p(), ctypes.c_void_p()
            if _call(monikers, 3, 1, ctypes.byref(moniker), None) != 0:                          # Next
                return devices
            try:
                _call(moniker, 9, None, None, _guid("55272A00-42CB-11CE-8135-00AA004BB851"), ctypes.byref(bag))
                name = _read(oleaut32, bag, "FriendlyName") or f"Camera {len(devices)}"
                devices.append((name, _read(oleaut32, bag, "DevicePath")))
            finally:
                _release(bag); _release(moniker)
    finally:
        _release(monikers); _release(dev_enum)
        if initialized:
            ole32.CoUninitialize()


def _read(oleaut32, bag, key):
    var = _Variant()
    if not bag or _call(bag, 3, ctypes.c_wchar_p(key), ctypes.byref(var), None) != 0:            # IPropertyBag::Read
        return ""
    text = ctypes.wstring_at(var.value) if var.vt == 8 and var.value else ""                     # VT_BSTR
    oleaut32.VariantClear(ctypes.byref(var))
    return text


if __name__ == "__main__":
    for c in list_cameras():
        print(f"{c.index}  {c.kind:9s} {c.name}")
