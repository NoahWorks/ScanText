; 摹字 MoType 安装包 - MUI2 现代界面, 与软件同一套设计语言(暖中性/陶土橙/说人话)
; 当前用户安装, 新版直接覆盖旧版, 设置保留
Unicode True
!include "MUI2.nsh"

Name "摹字 MoType"
Caption "安装摹字 MoType"
OutFile "MoType-V2.1-Setup.exe"
InstallDir "$LOCALAPPDATA\Programs\MoType"
InstallDirRegKey HKCU "Software\MoType" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
BrandingText "摹字 MoType V2.1"
VIProductVersion "2.1.0.0"
VIAddVersionKey "ProductName" "摹字 MoType"
VIAddVersionKey "FileDescription" "摹字 MoType 安装程序"
VIAddVersionKey "FileVersion" "2.1.0"
VIAddVersionKey "ProductVersion" "2.1.0"

; ---- 界面: 暖中性底 + 陶土橙点缀, 无渐变无营销词 ----
!define MUI_ICON "src-tauri\icons\icon.ico"
!define MUI_UNICON "src-tauri\icons\icon.ico"
!define MUI_BGCOLOR FFFDFA
!define MUI_TEXTCOLOR 211D19
!define MUI_HEADERIMAGE
!define MUI_HEADERIMAGE_BITMAP "installer\header.bmp"
!define MUI_HEADERIMAGE_RIGHT
!define MUI_WELCOMEFINISHPAGE_BITMAP "installer\welcome.bmp"
!define MUI_UNWELCOMEFINISHPAGE_BITMAP "installer\welcome.bmp"
!define MUI_ABORTWARNING
!define MUI_ABORTWARNING_TEXT "还没装完，确定要退出吗？"

!define MUI_WELCOMEPAGE_TITLE "安装摹字 MoType"
!define MUI_WELCOMEPAGE_TEXT "改图片和 PDF 里的字，改字像原字；模仿手写，手写像本人。$\r$\n$\r$\n装到当前用户，不用管理员权限。已经装过旧版的话，会换成新名字，设置保留。$\r$\n$\r$\n点「下一步」继续。"
!define MUI_DIRECTORYPAGE_TEXT_TOP "装到这个文件夹。换位置点「浏览」。需要的空间在下面。"
!define MUI_INSTFILESPAGE_FINISHHEADER_TEXT "装好了"
!define MUI_INSTFILESPAGE_FINISHHEADER_SUBTEXT "摹字 MoType 已经装到这台电脑。"
!define MUI_FINISHPAGE_TITLE "装好了"
!define MUI_FINISHPAGE_TEXT "桌面和开始菜单都有「摹字 MoType」快捷方式。$\r$\n$\r$\n第一次打开会出欢迎页，之后直接进编辑页。"
!define MUI_FINISHPAGE_RUN "$INSTDIR\MoType.exe"
!define MUI_FINISHPAGE_RUN_TEXT "现在打开摹字 MoType"
!define MUI_UNWELCOMEPAGE_TITLE "卸载摹字 MoType"
!define MUI_UNWELCOMEPAGE_TEXT "会删掉摹字 MoType 程序和快捷方式。$\r$\n$\r$\n你导出过的图片不在删除范围。"
!define MUI_UNCONFIRMPAGE_TEXT_TOP "从这个文件夹卸载摹字 MoType："
!define MUI_UNFINISHPAGE_TITLE "已卸载"
!define MUI_UNFINISHPAGE_TEXT "摹字 MoType 已经从这台电脑移除。"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_WELCOME
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_UNPAGE_FINISH

!insertmacro MUI_LANGUAGE "SimpChinese"


Var OldDir
Var OldVer
Function .onInit
  StrCpy $OldDir ""
  StrCpy $OldVer ""
  ReadRegStr $OldDir HKCU "Software\ScanText" "InstallDir"
  ReadRegStr $OldVer HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ScanText" "DisplayVersion"
  ; 已装新名版时 InstallDirRegKey 已指向原目录, 覆盖更新保留设置
FunctionEnd

Section "摹字 MoType" SecMain
  SetOutPath "$INSTDIR"
  StrCmp $OldDir "" check_new
  DetailPrint "检测到旧版 $OldVer 安装($OldDir), 覆盖更新为摹字 MoType, 设置保留"
  Goto install_go
  check_new:
  ReadRegStr $3 HKCU "Software\MoType" "InstallDir"
  StrCmp $3 "" install_go
  DetailPrint "检测到已安装摹字 MoType($3), 覆盖更新, 设置保留"
  install_go:
  DetailPrint "正在安装摹字 MoType…"
  File "MoType.exe"
  File "WebView2Loader.dll"
  ; GPU 擦字: MI-GAN 模型 + ONNX Runtime DirectML(有卡加速, 无卡 CPU 回退)
  SetOutPath "$INSTDIR\models"
  File "models\migan_pipeline_v2.onnx"
  File "models\LICENSE-MIGAN.txt"
  File "models\ppocr_server_rec.onnx"
  File "models\ppocr_keys_v1.txt"
  File "models\ppocr_rec.onnx"
  File "models\LICENSE-PPOCR.txt"
  File "models\single_char_A_grid16_73.onnx"
  File "models\combo74_style_encoder.onnx"
  File "models\combo74_style_encoder.onnx.data"
  File "models\combo74_discriminator.onnx"
  File "models\combo74_discriminator.onnx.data"
  File "models\onnx_manifest.json"
  SetOutPath "$INSTDIR\fonts"
  File "fonts\ArchitectsDaughter-Regular.ttf"
  File "fonts\Caveat-Variable.ttf"
  File "fonts\GochiHand-Regular.ttf"
  File "fonts\IndieFlower-Regular.ttf"
  File "fonts\Kalam-Regular.ttf"
  File "fonts\LiuJianMaoCao-Regular.ttf"
  File "fonts\LongCang-Regular.ttf"
  File "fonts\MaShanZheng-Regular.ttf"
  File "fonts\MaokenYingBiKaiShuJ.ttf"
  File "fonts\LXGWWenKaiLite-Light.ttf"
  File "fonts\PatrickHand-Regular.ttf"
  File "fonts\ZCOOLKuaiLe-Regular.ttf"
  File "fonts\ZCOOLQingKeHuangYou-Regular.ttf"
  File "fonts\ZCOOLXiaoWei-Regular.ttf"
  File "fonts\ZhiMangXing-Regular.ttf"
  File "fonts\OFL-architectsdaughter.txt"
  File "fonts\OFL-caveat.txt"
  File "fonts\OFL-gochihand.txt"
  File "fonts\OFL-indieflower.txt"
  File "fonts\OFL-kalam.txt"
  File "fonts\OFL-liujianmaocao.txt"
  File "fonts\OFL-longcang.txt"
  File "fonts\OFL-mashanzheng.txt"
  File "fonts\OFL-maokenyingbikaishu.txt"
  File "fonts\OFL-lxgw-wenkai-lite.txt"
  File "fonts\OFL-patrickhand.txt"
  File "fonts\OFL-zcoolkuaile.txt"
  File "fonts\OFL-zcoolqingkehuangyou.txt"
  File "fonts\OFL-zcoolxiaowei.txt"
  File "fonts\OFL-zhimangxing.txt"
  SetOutPath "$INSTDIR"
  File "onnxruntime.dll"
  File "onnxruntime_providers_shared.dll"
  File "DirectML.dll"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  WriteRegStr HKCU "Software\MoType" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MoType" "DisplayName" "摹字 MoType"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MoType" "DisplayVersion" "2.1.0"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MoType" "Publisher" "摹字 MoType"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MoType" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MoType" "DisplayIcon" "$INSTDIR\MoType.exe"
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MoType" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MoType" "NoRepair" 1
  ; WebView2 运行时检测: 缺了打开是空白, 弹窗给下载页
  ReadRegStr $0 HKLM "SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" "pv"
  StrCmp $0 "" 0 +3
  ReadRegStr $0 HKCU "Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" "pv"
  StrCmp $0 "" 0 +2
  MessageBox MB_OK|MB_ICONEXCLAMATION "没检测到 WebView2 运行时，摹字 MoType 打开会是空白。点确定打开微软下载页，装完再打开。" IDOK +2
  ExecShell "open" "https://developer.microsoft.com/microsoft-edge/webview2/"
  ; 改名迁移: 清旧版已知程序文件与快捷方式(导出图片不在安装目录, 不动)
  StrCpy $2 $OldDir
  StrCmp $2 "" old_done
  Delete "$2\ScanText.exe"
  StrCmp $2 "$INSTDIR" old_done
  Delete "$2\WebView2Loader.dll"
  Delete "$2\onnxruntime.dll"
  Delete "$2\onnxruntime_providers_shared.dll"
  Delete "$2\DirectML.dll"
  Delete "$2\Uninstall.exe"
  RMDir /r "$2\models"
  RMDir /r "$2\fonts"
  RMDir "$2"
  old_done:
  Delete "$DESKTOP\ScanText.lnk"
  RMDir /r "$SMPROGRAMS\ScanText"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ScanText"
  DeleteRegKey HKCU "Software\ScanText"
  CreateShortcut "$DESKTOP\摹字 MoType.lnk" "$INSTDIR\MoType.exe"
  CreateDirectory "$SMPROGRAMS\摹字 MoType"
  CreateShortcut "$SMPROGRAMS\摹字 MoType\摹字 MoType.lnk" "$INSTDIR\MoType.exe"
SectionEnd

Section "Uninstall"
  Delete "$INSTDIR\MoType.exe"
  Delete "$INSTDIR\WebView2Loader.dll"
  Delete "$INSTDIR\onnxruntime.dll"
  Delete "$INSTDIR\onnxruntime_providers_shared.dll"
  Delete "$INSTDIR\DirectML.dll"
  Delete "$INSTDIR\models\migan_pipeline_v2.onnx"
  Delete "$INSTDIR\models\LICENSE-MIGAN.txt"
  Delete "$INSTDIR\models\ppocr_server_rec.onnx"
  Delete "$INSTDIR\models\ppocr_keys_v1.txt"
  Delete "$INSTDIR\models\ppocr_rec.onnx"
  Delete "$INSTDIR\models\LICENSE-PPOCR.txt"
  RMDir "$INSTDIR\models"
  Delete "$INSTDIR\fonts\ArchitectsDaughter-Regular.ttf"
  Delete "$INSTDIR\fonts\Caveat-Variable.ttf"
  Delete "$INSTDIR\fonts\GochiHand-Regular.ttf"
  Delete "$INSTDIR\fonts\IndieFlower-Regular.ttf"
  Delete "$INSTDIR\fonts\Kalam-Regular.ttf"
  Delete "$INSTDIR\fonts\LiuJianMaoCao-Regular.ttf"
  Delete "$INSTDIR\fonts\LongCang-Regular.ttf"
  Delete "$INSTDIR\fonts\MaShanZheng-Regular.ttf"
  Delete "$INSTDIR\fonts\MaokenYingBiKaiShuJ.ttf"
  Delete "$INSTDIR\fonts\LXGWWenKaiLite-Light.ttf"
  Delete "$INSTDIR\fonts\PatrickHand-Regular.ttf"
  Delete "$INSTDIR\fonts\ZCOOLKuaiLe-Regular.ttf"
  Delete "$INSTDIR\fonts\ZCOOLQingKeHuangYou-Regular.ttf"
  Delete "$INSTDIR\fonts\ZCOOLXiaoWei-Regular.ttf"
  Delete "$INSTDIR\fonts\ZhiMangXing-Regular.ttf"
  Delete "$INSTDIR\fonts\OFL-architectsdaughter.txt"
  Delete "$INSTDIR\fonts\OFL-caveat.txt"
  Delete "$INSTDIR\fonts\OFL-gochihand.txt"
  Delete "$INSTDIR\fonts\OFL-indieflower.txt"
  Delete "$INSTDIR\fonts\OFL-kalam.txt"
  Delete "$INSTDIR\fonts\OFL-liujianmaocao.txt"
  Delete "$INSTDIR\fonts\OFL-longcang.txt"
  Delete "$INSTDIR\fonts\OFL-mashanzheng.txt"
  Delete "$INSTDIR\fonts\OFL-maokenyingbikaishu.txt"
  Delete "$INSTDIR\fonts\OFL-lxgw-wenkai-lite.txt"
  Delete "$INSTDIR\fonts\OFL-patrickhand.txt"
  Delete "$INSTDIR\fonts\OFL-zcoolkuaile.txt"
  Delete "$INSTDIR\fonts\OFL-zcoolqingkehuangyou.txt"
  Delete "$INSTDIR\fonts\OFL-zcoolxiaowei.txt"
  Delete "$INSTDIR\fonts\OFL-zhimangxing.txt"
  RMDir "$INSTDIR\fonts"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  Delete "$DESKTOP\摹字 MoType.lnk"
  Delete "$DESKTOP\ScanText.lnk"
  RMDir /r "$SMPROGRAMS\摹字 MoType"
  RMDir /r "$SMPROGRAMS\ScanText"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MoType"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ScanText"
  DeleteRegKey HKCU "Software\MoType"
  DeleteRegKey HKCU "Software\ScanText"
SectionEnd
