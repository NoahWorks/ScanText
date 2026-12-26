; ScanText NSIS installer - current user, overwrite upgrade keeps settings
Unicode True
Name "ScanText"
OutFile "ScanText-V2.1-Setup.exe"
InstallDir "$LOCALAPPDATA\Programs\ScanText"
InstallDirRegKey HKCU "Software\ScanText" "InstallDir"
RequestExecutionLevel user
SetCompressor zlib

Page directory
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles

Section "ScanText" SecMain
  SetOutPath "$INSTDIR"
  ; overwrite upgrade: close running app first if possible
  File "ScanText.bin"
  ExecWait 'cmd /c move /y "$INSTDIR\ScanText.bin" "$INSTDIR\ScanText.exe"'
  File "WebView2Loader.zip"
  ExecWait 'powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -Force $INSTDIR\WebView2Loader.zip $INSTDIR"'
  Delete "$INSTDIR\WebView2Loader.zip"
  ; GPU 擦字: MI-GAN 模型 + ONNX Runtime DirectML(客户有卡真加速,无卡CPU回退)
  SetOutPath "$INSTDIR\models"
  File "models\migan_pipeline_v2.onnx"
  File "models\LICENSE-MIGAN.txt"
  File "models\ppocr_rec.onnx"
  File "models\LICENSE-PPOCR.txt"
  SetOutPath "$INSTDIR"
  File "onnxruntime.dll"
  File "onnxruntime_providers_shared.dll"
  File "DirectML.dll"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  WriteRegStr HKCU "Software\ScanText" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ScanText" "DisplayName" "ScanText"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ScanText" "DisplayVersion" "2.1.0"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ScanText" "Publisher" "ScanText"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ScanText" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ScanText" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ScanText" "NoRepair" 1
  CreateShortcut "$DESKTOP\ScanText.lnk" "$INSTDIR\ScanText.exe"
  CreateDirectory "$SMPROGRAMS\ScanText"
  CreateShortcut "$SMPROGRAMS\ScanText\ScanText.lnk" "$INSTDIR\ScanText.exe"
SectionEnd

Section "Uninstall"
  Delete "$INSTDIR\ScanText.exe"
  Delete "$INSTDIR\WebView2Loader.dll"
  Delete "$INSTDIR\onnxruntime.dll"
  Delete "$INSTDIR\onnxruntime_providers_shared.dll"
  Delete "$INSTDIR\DirectML.dll"
  Delete "$INSTDIR\models\migan_pipeline_v2.onnx"
  Delete "$INSTDIR\models\LICENSE-MIGAN.txt"
  Delete "$INSTDIR\models\ppocr_rec.onnx"
  Delete "$INSTDIR\models\LICENSE-PPOCR.txt"
  RMDir "$INSTDIR\models"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  Delete "$DESKTOP\ScanText.lnk"
  RMDir /r "$SMPROGRAMS\ScanText"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ScanText"
  DeleteRegKey HKCU "Software\ScanText"
SectionEnd
