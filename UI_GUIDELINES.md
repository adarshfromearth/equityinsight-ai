# UI guidelines

Strict rules for every screen in EquityInsight AI. If a change needs an exception, remove something instead.
Colors refer to `THEME` in `main.py`. Styles live in `STYLE` in the same file.

## Typography

Four sizes and two weights. Nothing else.

| Role | Size / line height | Weight | Use |
|---|---|---|---|
| Hero number | 28 / 32px | 600 | The few figures that answer the page's main question |
| Section title | 20 / 28px | 600 | Company name, section headings, secondary figures |
| Body | 14 / 20px | 400 | Text, table cells, buttons, tabs. Use 600 for emphasis |
| Muted caption | 12 / 16px | 400 | Labels, dates, sources, notes |

- Weights are 400 and 600. Do not use 500.
- Set `font-variant-numeric: tabular-nums` on every price, ratio, percentage and date, including popovers and tooltips.
- One title per section. If an expander names the section, its content does not repeat the name.
- Use sentence case for titles and labels.

## Color

- **Surfaces:** neutral only (`canvas`, `card`, `card_hover`).
- **Text:** `text` for content, `muted` for labels and secondary text.
- **Accent:** `gold` is the only accent. Use it for the primary action, the selected state and the fair value figure or marker. Never use it for a verdict.
- **Green and red:** `emerald` and `rose` only show valuation or direction, such as upside, price change or a passed or failed check. Neutral results use `text` or `muted`.
- Do not color headings, category names, icons or borders green or red.
- Never rely on color alone. Pair it with a sign or a word.

## Spacing

- Margins, padding and gaps use **4, 8, 12, 16, 24 or 32px** only.
- 4–8px inside a group, 12–16px between related items, 24–32px between sections.
- The gap between sections must be larger than any gap inside them.

## Borders and surfaces

- **Never put a bordered box inside a bordered box.** An expander, card, popover or `st.container(border=True)` counts as a box. Its content is flat.
- Separate items inside a box with whitespace first, then a 1px bottom divider in `line`. No divider after the last item.
- Do not draw a box around a single metric, sentence or badge.
- Inputs, buttons and scrolling data tables may keep their own outline.

## Content

- Show each figure once per view. The sticky quote bar is the only allowed repeat.
- Do not add a label that restates its value or the heading above it.
- At most one badge per section, and only for a status the text does not already state.
- State a source note or disclaimer once, in the footer or next to the one item it covers.

## Before merging a UI change

- [ ] Only the four sizes, two weights and six spacing values are used
- [ ] No box inside a box, checked with every expander open
- [ ] No figure, title or status repeated in the same view
- [ ] Green and red only show valuation or direction
- [ ] Checked in Simple and Analyst Mode, at desktop and phone widths
