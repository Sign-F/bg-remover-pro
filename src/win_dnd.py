"""Pure-Python native Windows Drag-and-Drop (WM_DROPFILES) via ctypes.

Works seamlessly in 64-bit and 32-bit Windows PyInstaller executables without
requiring external tkdnd DLLs. Safely no-ops on macOS/Linux.
"""

from __future__ import annotations

import sys
from typing import Callable, List


def enable_windows_file_drop(widget, callback: Callable[[List[str]], None]) -> bool:
    """Attach a Win32 WM_DROPFILES handler to a Tkinter/CustomTkinter top-level window.

    Returns True if native drag-and-drop was attached, False otherwise.
    """
    if sys.platform != "win32":
        return False

    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        shell32 = ctypes.windll.shell32

        is_64bit = sys.maxsize > 2**32
        LONG_PTR = ctypes.c_longlong if is_64bit else ctypes.c_long
        UINT_PTR = ctypes.c_ulonglong if is_64bit else ctypes.c_ulong

        GWLP_WNDPROC = -4
        WM_DROPFILES = 0x0233

        WNDPROC = ctypes.WINFUNCTYPE(
            LONG_PTR,
            wintypes.HWND,
            wintypes.UINT,
            UINT_PTR,
            LONG_PTR,
        )

        # Configure exact prototypes so 64-bit pointers are never truncated
        set_window_long_ptr = (
            user32.SetWindowLongPtrW if is_64bit else user32.SetWindowLongW
        )
        set_window_long_ptr.argtypes = [wintypes.HWND, ctypes.c_int, LONG_PTR]
        set_window_long_ptr.restype = LONG_PTR

        call_window_proc = user32.CallWindowProcW
        call_window_proc.argtypes = [
            LONG_PTR,
            wintypes.HWND,
            wintypes.UINT,
            UINT_PTR,
            LONG_PTR,
        ]
        call_window_proc.restype = LONG_PTR

        shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
        shell32.DragAcceptFiles.restype = None

        shell32.DragQueryFileW.argtypes = [
            wintypes.HANDLE,
            wintypes.UINT,
            wintypes.LPWSTR,
            wintypes.UINT,
        ]
        shell32.DragQueryFileW.restype = wintypes.UINT

        shell32.DragFinish.argtypes = [wintypes.HANDLE]
        shell32.DragFinish.restype = None

        widget.update_idletasks()
        # For Tkinter top-level windows, GetParent(winfo_id()) is the outer Win32 frame HWND
        child_hwnd = widget.winfo_id()
        hwnd = user32.GetParent(child_hwnd) or child_hwnd

        shell32.DragAcceptFiles(hwnd, True)

        prev_wndproc_holder = [0]

        def _wndproc(h_wnd, msg, w_param, l_param):
            if msg == WM_DROPFILES:
                hdrop = wintypes.HANDLE(w_param)
                try:
                    count = shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0)
                    paths: List[str] = []
                    for i in range(count):
                        length = shell32.DragQueryFileW(hdrop, i, None, 0)
                        buf = ctypes.create_unicode_buffer(length + 1)
                        shell32.DragQueryFileW(hdrop, i, buf, length + 1)
                        if buf.value:
                            paths.append(buf.value)
                    if paths:
                        widget.after(0, lambda p=paths: callback(p))
                finally:
                    shell32.DragFinish(hdrop)
                return 0
            return call_window_proc(prev_wndproc_holder[0], h_wnd, msg, w_param, l_param)

        wndproc_cb = WNDPROC(_wndproc)
        # Keep strong reference on the widget so Python GC never frees the callback
        widget._win_dnd_proc_ref = wndproc_cb
        prev_proc = set_window_long_ptr(
            hwnd,
            GWLP_WNDPROC,
            ctypes.cast(wndproc_cb, ctypes.c_void_p).value,
        )
        prev_wndproc_holder[0] = prev_proc
        return True
    except Exception:
        return False
