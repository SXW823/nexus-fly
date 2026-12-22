#!/bin/sh
# Build paper.pdf and the arXiv source (arxiv/) from paper.md (pandoc and pdflatex)
set -e; cd "$(dirname "$0")"
rm -rf arxiv; mkdir -p arxiv/figures; cp figures/*.pdf arxiv/figures/
sed 's/figures\/\(fig[0-9a-z_]*\)\.png/figures\/\1.pdf/' paper.md > .tmp.md
pandoc .tmp.md -s -f markdown -o arxiv/paper.tex -H head.tex --lua-filter=refs.lua -N -V documentclass=article -V fontsize=11pt -V geometry:a4paper,margin=2.5cm -V fontfamily=lmodern -V colorlinks=true -V linkcolor=black -V urlcolor=blue!60!black
rm .tmp.md
cd arxiv; for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null; done
mv paper.pdf ..; rm -f paper.aux paper.log paper.out
