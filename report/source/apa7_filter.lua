-- apa7_filter.lua: turn the report's fenced divs into apa7 LaTeX floats and environments.
-- Figure/table numbers come from apa7 itself, so the "Figure N" / "Table N" lines are dropped;
-- apa7 also prints "Note." itself, so that word is removed from the notes.
local stringify = pandoc.utils.stringify

local function latex(inlines)
  local out = pandoc.write(pandoc.Pandoc({pandoc.Plain(inlines)}), "latex")
  return (out:gsub("%s+$", ""))
end

local function without_note_label(inlines)
  local out = pandoc.List()
  for i, x in ipairs(inlines) do
    if not ((i == 1 and x.t == "Emph" and stringify(x) == "Note.") or (i == 2 and x.t == "Space")) then
      out:insert(x)
    end
  end
  return out
end

local function graphic(img)
  local src = img.src:gsub("%.svg$", ".pdf")
  return "\\centering\\includegraphics[width=\\linewidth]{" .. src .. "}"
end

local appendix_started = false

function Header(h)
  if h.classes:includes("appendix") then
    if not appendix_started then
      appendix_started = true
      return pandoc.RawBlock("latex", "\\appendix")
    end
    return {}
  end
end

function Div(el)
  local c = el.classes
  if c:includes("titlepage") or c:includes("papertitle") then
    return {}
  end
  if c:includes("apptitle") then
    return pandoc.RawBlock("latex", "\\section{" .. latex(el.content[1].content[1].content) .. "}")
  end
  if c:includes("refs") then
    local out = {pandoc.RawBlock("latex", "\\begin{apareferences}")}
    for _, b in ipairs(el.content) do table.insert(out, b) end
    table.insert(out, pandoc.RawBlock("latex", "\\end{apareferences}"))
    return out
  end
  if c:includes("noindent") then
    local out = {pandoc.RawBlock("latex", "\\noindent")}
    for _, b in ipairs(el.content) do table.insert(out, b) end
    return out
  end
  if c:includes("fig") or c:includes("tbl") then
    local env = c:includes("fig") and "figure" or "table"
    local caption, note, pic = "", nil, nil
    local inner = {}
    for _, b in ipairs(el.content) do
      if (b.t == "Para" or b.t == "Plain") and #b.content > 0 then
        local first = b.content[1]
        if first.t == "Strong" and #b.content == 1 then
          -- "Figure N" / "Table N" label: numbered by apa7
        elseif first.t == "Image" then
          pic = graphic(first)
        elseif first.t == "Emph" and stringify(first) == "Note." then
          note = latex(without_note_label(b.content))
        elseif first.t == "Emph" and #b.content == 1 then
          caption = latex(first.content)
        else
          table.insert(inner, pandoc.write(pandoc.Pandoc({b}), "latex"))
        end
      elseif b.t == "Figure" then
        pandoc.walk_block(b, {Image = function(img) pic = graphic(img) end})
      elseif b.t == "RawBlock" and b.format == "latex" then
        table.insert(inner, b.text)
      else
        table.insert(inner, pandoc.write(pandoc.Pandoc({b}), "latex"))
      end
    end
    local parts = {"\\begin{" .. env .. "}[!htbp]", "\\caption{" .. caption .. "}"}
    if pic then table.insert(parts, pic) end
    for _, x in ipairs(inner) do table.insert(parts, x) end
    if note then
      table.insert(parts, (env == "figure" and "\\figurenote{" or "\\tablenote{") .. note .. "}")
    end
    table.insert(parts, "\\end{" .. env .. "}")
    return pandoc.RawBlock("latex", table.concat(parts, "\n"))
  end
  return el.content
end
