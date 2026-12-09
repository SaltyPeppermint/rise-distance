// Exact Term Counting & Novel Frontier Analysis — Touying + Fletcher Slidedeck
// Compile with: typst compile typst/main.typ

#import "theme.typ": *

#show: slides-theme.with(
  title: [Exact Term Counting & Novel Frontier Analysis],
  subtitle: [Size-Layered Dynamic Programming over Cyclic E-Graphs],
  author: [Nicole Heinimann],
  // Set to `true` to collapse #pause animations into a static handout PDF.
  handout: true,
)

#title-slide()

#include "sections/01_whole_dp.typ"
#include "sections/02_generic_opt.typ"
#include "sections/03_frontier.typ"
#include "sections/04_frontier_opt.typ"
#include "sections/05_drawing_summary.typ"
