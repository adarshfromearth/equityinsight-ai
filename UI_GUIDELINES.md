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

- **One exception:** the executive thesis on the Overview uses IBM Plex Serif at 17 / 28px in near-white (`#F7F7F5`), at most 920px wide. Do not use the serif or this size anywhere else.
- Weights are 400 and 600. Do not use 500.
- Set `font-variant-numeric: tabular-nums` on every price, ratio, percentage and date, including popovers and tooltips.
- One title per section. If an expander names the section, its content does not repeat the name.
- Use sentence case for titles and labels.

## Color

- **Surfaces:** a neutral page (`canvas`) with cards one muted slate step above it (`card`, `card_hover`). Card borders use `line`. `.streamlit/config.toml` repeats `card` and `line` for native widgets, so change both together.
- **Text:** `text` for content, `muted` for labels and secondary text.
- **Accent:** `gold` is the only accent. Use it for the primary action, the selected state, the fair value figure or marker the active ticker among its peers and the rule beside the executive thesis. Never use it for a verdict.
- **Green and red:** `emerald` and `rose` only show valuation or direction, such as upside, price change, profit or loss, or a passed or failed check. Neutral results use `text` or `muted`.
- **SWOT exception:** in Key risks & opportunities, the headings, bullet markers and bold lead-ins use `emerald_soft` for Strengths and Opportunities and `rose_soft` for Weaknesses and Threats. Body copy stays `text`. Keep all three at 4.5:1 or better on `canvas` and `card`.
- Do not color any other headings, category names, icons or borders green or red.
- Never rely on color alone. Pair it with a sign or a word.

### Charts

- **Revenue and profit:** revenue is muted steel (`REVENUE_BAR`), net profit is `emerald` and a loss is `rose`.
- **Peers:** the active ticker is larger and `gold`, with a light gold tint on its table row. Peers are small and `steel`.
- **Sales breakdown:** each cost keeps its own muted hue from `SALES_COLORS`. Profit kept is the lightest segment, never green. Check any new hue for color blindness against `card`.

## Spacing

- Margins, padding and gaps use **4, 8, 12, 16, 24 or 32px** only.
- 4–8px inside a group, 12–16px between related items, 24–32px between sections.
- The gap between sections must be larger than any gap inside them.

## Borders and surfaces

- **Never put a bordered box inside a bordered box.** An expander, card, popover or `st.container(border=True)` counts as a box. Its content is flat.
- Separate items inside a box with whitespace first, then a 1px bottom divider in `line`. No divider after the last item.
- Do not draw a box around a single metric, sentence or badge.
- Inputs, buttons and scrolling data tables may keep their own outline.
- A lead section may sit on a `card` surface if nothing inside it is a box. Sections that hold expanders stay flat.
- Long source text, such as 10-K excerpts, scrolls inside a borderless area up to 480px high.

## Content

- The full executive thesis sits directly under the verdict card, always open. It is flat text with a 2px gold rule on its left edge, not a card. Only the personal note below it is collapsed.
- Hide an action that has nothing to act on, such as a summary button with no headlines.
- When fair value falls outside the 52-week range, state how far in percent.
- Core ratios appear on the Overview only. Lists of filing links stay behind a toggle.
- Show each figure once per view. The sticky quote bar is the only allowed repeat.
- Do not add a label that restates its value or the heading above it.
- At most one badge per section, and only for a status the text does not already state.
- State a source note or disclaimer once, in the footer or next to the one item it covers.

## Before merging a UI change

- [ ] Only the four sizes, two weights and six spacing values are used, apart from the executive thesis
- [ ] No box inside a box, checked with every expander open
- [ ] No figure, title or status repeated in the same view
- [ ] Green and red only show valuation or direction, apart from the SWOT headings and lead-ins
- [ ] Checked in Simple and Analyst Mode, at desktop and phone widths
