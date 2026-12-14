/* Windowed host for the private CPython runtime next to ChessVision.exe. */
#include <Python.h>
#include <windows.h>

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, LPWSTR args, int show)
{
    wchar_t image[32768];
    DWORD length = GetModuleFileNameW(NULL, image, ARRAYSIZE(image));
    if (!length || length >= ARRAYSIZE(image))
        return 1;

    /* Never use a caller-supplied Python command, module, or import path. */
    const BOOL check = wcscmp(args, L"--check-install") == 0;
    wchar_t *argv[] = {
        image, L"-I", L"-B", L"-m",
        check ? L"check_install" : L"chess_overlay.main", NULL
    };
    int result = Py_Main(5, argv);
    if (result && !check)
        MessageBoxW(NULL, L"ChessVision could not start. Check chess_overlay.log in the "
                    L"installation folder or run the installer again.",
                    L"ChessVision Overlay", MB_OK | MB_ICONERROR);
    return result;
}
