// Shared palette, helpers, and Touying/Fletcher setup for yolk slides.

#import "@preview/touying:0.8.0": *
#import themes.metropolis: *
#import "@preview/fletcher:0.6.0" as fletcher: diagram, edge, node

// Color palette
#let navy = rgb("#0f172a")
#let slate = rgb("#334155")
#let muted = rgb("#64748b")
#let accent = rgb("#2563eb")
#let accent-light = rgb("#eff6ff")
#let teal = rgb("#0d9488")
#let teal-light = rgb("#f0fdfa")
#let amber = rgb("#d97706")
#let amber-light = rgb("#fffbeb")
#let rose = rgb("#e11d48")
#let rose-light = rgb("#fff1f2")
#let border = rgb("#cbd5e1")
#let bg-code = rgb("#f1f5f9")

#let callout(title: none, color: accent, bg: accent-light, body) = block(
  width: 100%,
  fill: bg,
  stroke: (left: 3.5pt + color),
  radius: (right: 4pt),
  inset: (x: 11pt, y: 8pt),
)[
  #if title != none [
    #text(weight: "bold", fill: color, size: 0.92em, title)
    #v(2pt)
  ]
  #set text(size: 0.9em)
  #body
]

#let slides-theme(
  title: [],
  subtitle: [],
  author: [],
  institution: [],
  handout: false,
  body,
) = {
  show: metropolis-theme.with(
    aspect-ratio: "16-9",
    footer: self => self.info.institution,
    config-info(
      title: title,
      subtitle: subtitle,
      author: author,
      date: datetime.today(),
      institution: institution,
    ),
    config-colors(
      primary: accent,
      primary-light: rgb("#93c5fd"),
      secondary: teal,
      neutral-lightest: white,
      neutral-dark: slate,
      neutral-darkest: navy,
    ),
    config-common(handout: handout),
  )

  set text(font: ("Fira Sans", "Liberation Sans", "DejaVu Sans"), size: 16pt)
  set par(leading: 0.65em)
  show footnote.entry: set text(size: 11.5pt, fill: muted)
  show math.equation: set text(font: ("Fira Math", "New Computer Modern Math"))
  show raw: set text(font: ("Fira Mono", "DejaVu Sans Mono"))

  show raw.where(block: false): it => box(
    fill: bg-code,
    inset: (x: 2.5pt, y: 0pt),
    outset: (y: 2pt),
    radius: 2.5pt,
    text(fill: navy, it),
  )

  show raw.where(block: true): set text(size: 12pt)
  show raw.where(block: true): it => block(
    width: 100%,
    fill: rgb("#f8fafc"),
    stroke: 0.75pt + border,
    radius: 5pt,
    inset: 9pt,
    text(fill: navy, it),
  )

  body
}
