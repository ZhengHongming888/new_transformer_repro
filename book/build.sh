#!/usr/bin/env bash
# Build the book PDF: ./build.sh   -> book/main.pdf (copied to book/Build_a_Modern_LLM_From_Scratch_v2.pdf)
set -e
cd "$(dirname "$0")"
sudo -n docker run --rm -v "$(cd .. && pwd)":/repo -w /repo/book book-tex bash -c \
 "xelatex -interaction=nonstopmode main.tex >/dev/null; bibtex main >/dev/null; xelatex -interaction=nonstopmode main.tex >/dev/null; xelatex -interaction=nonstopmode main.tex >/dev/null; grep -E '^!' -A3 main.log | head -20; echo overfull: \$(grep -c Overfull main.log); grep -E 'undefined' main.log | sort -u | head; pdfinfo main.pdf | grep Pages"
cp main.pdf Build_a_Modern_LLM_From_Scratch_v2.pdf
