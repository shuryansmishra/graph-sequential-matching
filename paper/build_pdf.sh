#!/bin/sh
# Build PAPER.pdf from PAPER.md. Needs pandoc 3.1+ and `pip install typst`.
set -e
cd "$(dirname "$0")"
work=$(mktemp -d)
tail -n +4 PAPER.md | sed 's#(\.\./gnn_extension/\([A-Za-z_.]*\))#(https://github.com/shuryansmishra/graph-sequential-matching/blob/main/gnn_extension/\1)#g' > "$work/body.md"
pandoc "$work/body.md" -f markdown-implicit_figures -t typst -o "$work/body.typ"
sed -e 's/dot\.circle/dot.o/g' -e 's#\.\./gnn_extension/figures/#/gnn_extension/figures/#' "$work/body.typ" > paper_body.typ
cat > paper_main.typ <<'T'
#set document(title: "When a graph neural network does not help", author: "Shuryans Mishra")
#set page(paper: "a4", margin: (x: 2.1cm, y: 2.2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 10.5pt)
#set par(justify: true, leading: 0.62em)
#set table(stroke: (x, y) => (bottom: if y == 0 { 0.7pt } else { 0.3pt + luma(200) }), inset: (x: 5pt, y: 4pt))
#show table: set text(size: 8.5pt)
#show table: set par(justify: false)
#show heading: set block(above: 1.3em, below: 0.7em)
#show link: set text(fill: rgb("#0b4f8a"))
#let horizontalrule = line(length: 100%)
#align(center)[
  #text(size: 17pt, weight: "bold")[When a graph neural network does not help: link prediction and blossom matching for reciprocal introductions]
  #v(0.3em)
  Shuryans Mishra #h(1em) 30 December 2026
]
#v(0.6em)
#include "paper_body.typ"
T
"${PYTHON:-python3}" -c "import typst; typst.compile('paper_main.typ', output='PAPER.pdf', root='..')"
rm -r "$work" paper_body.typ paper_main.typ
