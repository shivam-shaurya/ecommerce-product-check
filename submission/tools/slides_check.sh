cd "/c/Users/shiva/Downloads/DIP project" || exit 1
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe submission/tools/build_slides.py || exit 1
rm -f submission/build/slides.pdf
powershell -NoProfile -ExecutionPolicy Bypass -File submission/tools/pptx_to_pdf.ps1 "C:\Users\shiva\Downloads\DIP project\submission\build\slides.pptx" "C:\Users\shiva\Downloads\DIP project\submission\build\slides.pdf"
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe submission/tools/common.py submission/build/slides.pdf | tail -2
