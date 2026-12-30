#!/usr/bin/env bash
# Compile one chapter on its own: ./check.sh ch05_inference   -> prints errors, warnings summary and page count
set -e
cd "$(dirname "$0")"
CH=$1; T=$(mktemp -d /tmp/opencode/bookchk_XXXX)
cp -r preamble.tex refs.bib chapters answers figures "$T"/ 2>/dev/null || true
mkdir -p "$T/docs" && cp -r ../docs/figures "$T/docs/"
sed -i 's#{../docs/figures/}#{docs/figures/}#' "$T/preamble.tex"
cat > "$T/one.tex" <<TEX
\documentclass[10pt,openany]{book}
\input{preamble}
\begin{document}
\setcounter{chapter}{$(echo $CH | sed -E 's/ch0?([0-9]+)_.*/\1/')}\addtocounter{chapter}{-1}
\input{chapters/$CH}
\appendix\chapter{Answers}\input{answers/$CH}
\bibliographystyle{plainnat}\bibliography{refs}
\end{document}
TEX
sudo -n docker run --rm -v "$T":/book book-tex bash -c "xelatex -interaction=nonstopmode -halt-on-error one.tex >/dev/null; bibtex one >/dev/null 2>&1; xelatex -interaction=nonstopmode one.tex >/dev/null; xelatex -interaction=nonstopmode one.tex > run.log 2>&1; grep -E '^!|Error' -A3 one.log | head -30; grep -c 'Overfull' one.log | sed 's/^/overfull boxes: /'; grep -E 'undefined|Undefined' one.log | sort -u | head; pdfinfo one.pdf | grep Pages"
echo "pdf: $T/one.pdf"
