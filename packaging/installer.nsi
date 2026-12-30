; Windows installer (NSIS). Per user: no administrator rights needed. Built by scripts/build-windows.sh
Unicode true
!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "WordFunc.nsh"
!define NAME "Phonon Mode Viewer"
!define EXE "phonon-mode-viewer.exe"
!define UNINST "Software\Microsoft\Windows\CurrentVersion\Uninstall\PhononModeViewer"
!define PROGID "PhononModeViewer.File"
; where newer versions are looked for
!ifndef SITE
  !define SITE "https://github.com/bracerino/phonon-mode-viewer"
!endif

Name "${NAME}"
OutFile "${OUT}"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\${NAME}"
InstallDirRegKey HKCU "${UNINST}" "InstallLocation"
SetCompressor /SOLID lzma
BrandingText "${NAME} ${VERSION}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "${NAME}"
VIAddVersionKey "FileDescription" "${NAME} installer"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "MIT License"

!define MUI_ICON "${ROOT}/assets/icon.ico"
!define MUI_UNICON "${ROOT}/assets/icon.ico"
!define MUI_ABORTWARNING
!define MUI_COMPONENTSPAGE_SMALLDESC
!define MUI_FINISHPAGE_RUN "$INSTDIR\${EXE}"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "${ROOT}/LICENSE"
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

; If GitHub has a newer release, offer to download it and to continue with that installer.
; Without a connection or a public release the installation simply goes on. Not done in silent mode (/S).
Function .onInit
  ${If} ${Silent}
    Return
  ${EndIf}
  ; curl is a part of Windows 10 and 11
  StrCpy $1 "$WINDIR\Sysnative\curl.exe"
  ${IfNot} ${FileExists} "$1"
    StrCpy $1 "$SYSDIR\curl.exe"
  ${EndIf}
  ; .../releases/latest redirects to .../releases/tag/v<version>
  nsExec::ExecToStack '"$1" -s -o NUL -w "%{redirect_url}" --connect-timeout 3 --max-time 6 "${SITE}/releases/latest"'
  Pop $0
  Pop $2
  StrLen $3 "${SITE}/releases/tag/v"
  StrCpy $4 $2 $3
  ${If} $0 != 0
  ${OrIf} $4 != "${SITE}/releases/tag/v"
    Return
  ${EndIf}
  StrCpy $5 $2 "" $3 ; as in the tag, 0.2 or 0.2.0
  ${StrFilter} "$5" "1" "." "" $6 ; digits and dots only
  ${If} $5 == ""
  ${OrIf} $5 != $6
    Return
  ${EndIf}
  StrCpy $6 $5 ; as in the file name, 0.2.0
  ${WordFind} "$5" "." "#" $7
  ${If} $7 == 2
    StrCpy $6 "$5.0"
  ${EndIf}
  ${VersionCompare} "$6" "${VERSION}" $7
  ${If} $7 != 1
    Return
  ${EndIf}
  MessageBox MB_YESNO|MB_ICONQUESTION "A newer version of ${NAME} is available: $6 (this installer has ${VERSION}).$\r$\n$\r$\nDownload and install the newer version?" IDYES +2
  Return
  StrCpy $8 "$TEMP\PhononModeViewer-$6-setup.exe"
  Banner::show /NOUNLOAD "Downloading version $6..."
  nsExec::ExecToStack '"$1" -s -f -L --connect-timeout 10 --max-time 900 -o "$8" "${SITE}/releases/download/v$5/PhononModeViewer-$6-setup.exe"'
  Pop $0
  Pop $2
  Banner::destroy
  ${If} $0 == 0
    ClearErrors
    Exec '"$8"'
    ${IfNot} ${Errors}
      Quit
    ${EndIf}
  ${EndIf}
  Delete "$8"
  MessageBox MB_OK|MB_ICONEXCLAMATION "The newer version could not be downloaded. Version ${VERSION} will be installed instead."
FunctionEnd

Section "${NAME}" SecMain
  SectionIn RO
  SetOutPath "$INSTDIR"
  ClearErrors
  File "/oname=${EXE}" "${ROOT}/target/x86_64-pc-windows-gnu/release/${EXE}"
  IfErrors 0 +3
    MessageBox MB_ICONSTOP|MB_OK "The program file could not be written. Close ${NAME} if it is running, then try again." /SD IDOK
    Abort
  File "/oname=LICENSE.txt" "${ROOT}/LICENSE"
  File "${ROOT}/THIRD-PARTY.txt"
  WriteUninstaller "$INSTDIR\uninstall.exe"
  WriteRegStr HKCU "${UNINST}" "DisplayName" "${NAME}"
  WriteRegStr HKCU "${UNINST}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST}" "DisplayIcon" "$INSTDIR\${EXE}"
  WriteRegStr HKCU "${UNINST}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNINST}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINST}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST}" "NoRepair" 1
  SectionGetSize ${SecMain} $0
  WriteRegDWORD HKCU "${UNINST}" "EstimatedSize" $0
  ; offered under "Open with"; the default programs of these files are left alone
  WriteRegStr HKCU "Software\Classes\${PROGID}" "" "Phonon modes"
  WriteRegStr HKCU "Software\Classes\${PROGID}\shell\open\command" "" '"$INSTDIR\${EXE}" "%1"'
  WriteRegStr HKCU "Software\Classes\.npz\OpenWithProgids" "${PROGID}" ""
  WriteRegStr HKCU "Software\Classes\.yaml\OpenWithProgids" "${PROGID}" ""
SectionEnd

Section "Start menu shortcut"
  CreateShortcut "$SMPROGRAMS\${NAME}.lnk" "$INSTDIR\${EXE}"
SectionEnd

Section "Desktop shortcut"
  CreateShortcut "$DESKTOP\${NAME}.lnk" "$INSTDIR\${EXE}"
SectionEnd

; Windows (search index, virus scanner) may hold a file for a moment: try for up to 3 s
!macro Remove FILE
  ${For} $0 1 10
    ClearErrors
    Delete "${FILE}"
    ${IfNot} ${Errors}
      ${ExitFor}
    ${EndIf}
    Sleep 300
  ${Next}
!macroend

Section "Uninstall"
  !insertmacro Remove "$INSTDIR\${EXE}"
  ${If} ${FileExists} "$INSTDIR\${EXE}"
    MessageBox MB_ICONSTOP|MB_OK "${NAME} is still running. Close it, then uninstall again." /SD IDOK
    Abort
  ${EndIf}
  Delete "$INSTDIR\LICENSE.txt"
  Delete "$INSTDIR\THIRD-PARTY.txt"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"
  !insertmacro Remove "$SMPROGRAMS\${NAME}.lnk"
  !insertmacro Remove "$DESKTOP\${NAME}.lnk"
  DeleteRegKey HKCU "${UNINST}"
  DeleteRegKey HKCU "Software\Classes\${PROGID}"
  DeleteRegValue HKCU "Software\Classes\.npz\OpenWithProgids" "${PROGID}"
  DeleteRegValue HKCU "Software\Classes\.yaml\OpenWithProgids" "${PROGID}"
SectionEnd
