"""One group picker for mouse panels and user datasets. Only send aggregates to the browser."""

import pandas as pd
import streamlit as st

# The draft stays in the dialog until Apply. Large files incur no reads or plot
# redraws as a user types, selects a compartment, or changes individual rows.
_PICKER_HTML = """
<section>
  <div class="top">
    <input type="search" aria-label="Search groups" placeholder="Search groups…">
    <label class="chosen"><input type="checkbox"> Selected only</label>
  </div>
  <div class="actions">
    <button id="all">Select all</button><button id="none">Clear</button>
    <button id="invert">Invert</button><span></span>
    <button id="matches" hidden>Only matches</button>
  </div>
  <div class="grid header"><span id="by"></span><span id="units"></span>
    <span id="reps"></span><span></span></div>
  <div class="list" role="group" aria-label="Available groups"></div>
  <div class="bottom">
    <output aria-live="polite"></output><button id="cancel">Cancel</button>
    <button id="apply">Apply selection</button>
  </div>
</section>
"""

_PICKER_CSS = """
section {color:#19364c;font:14px Arial,sans-serif;--accent:#006c74;--line:#dce6eb}
.top,.actions,.bottom,.parent,label {display:flex;align-items:center;gap:8px}
.top {gap:16px}
input[type=search] {flex:1;min-width:0;font:inherit;color:inherit;padding:10px 12px;
  border:1px solid #c9d9e3;border-radius:8px;background:#fff}
input[type=checkbox]{accent-color:var(--accent);height:16px;width:16px;margin:0;flex-shrink:0}
input:focus-visible,button:focus-visible {outline:2px solid #00919a;outline-offset:1px}
.chosen {font-size:13px;gap:6px;white-space:nowrap}
.actions {margin:10px 0 12px;flex-wrap:wrap}
.actions span,output,.parent strong {flex:1}
button {border-radius:7px;border:1px solid var(--line);background:#fff;color:var(--accent);
  font:500 13px Arial,sans-serif;padding:7px 12px;cursor:pointer}
button:hover {background:#e5f4f3}
button:disabled {opacity:.48;cursor:default}
.grid {display:grid;align-items:center;grid-template-columns:minmax(0,1fr) 108px 90px 54px;
  gap:8px;padding:0 10px}
.no-rep .grid {grid-template-columns:minmax(0,1fr) 110px 54px}
.no-rep .grid> :nth-child(3){display:none}
.header,.parent {font-size:12px;color:#516c7d;background:#f4f7f9;font-weight:600;min-height:32px}
.header {border-radius:8px 8px 0 0;border:1px solid var(--line)}
.list {overflow:auto;max-height:min(41vh,383px);border:1px solid var(--line);border-top:0;
  border-radius:0 0 8px 8px;overscroll-behavior:contain}
.row {border-bottom:1px solid #e8eef1;min-height:40px}
.row:last-child {border-bottom:0}
.row:has(input:checked) {background:#f1faf9}
.row:hover {background:#e6f4f5}
label {cursor:pointer}
.row label {padding:10px 0;gap:10px;overflow-wrap:anywhere;line-height:1.28}
.row i {flex-shrink:0;width:9px;height:9px;border-radius:50%}
.row button,.parent button {color:var(--accent);border:0;background:transparent;padding:6px}
.row button:hover,.parent button:hover {text-decoration:underline}
.parent {padding:0 14px;background:#e7eef3}
.grid span:not(:first-child) {text-align:right;font-variant-numeric:tabular-nums}
.header span:first-child {overflow-wrap:anywhere}
.bottom {margin:14px 0 2px;flex-wrap:wrap}
output {color:#425e73;font-size:13px;line-height:1.45;min-width:115px}
#apply,#cancel {padding:10px 13px;font-size:14px}
#apply {background:var(--accent);color:white;border-color:var(--accent)}
#apply:hover {background:#00545b}
.empty {color:#516c7d;padding:22px;text-align:center}
@media (max-width:530px) {
  .grid,.no-rep .grid {grid-template-columns:minmax(0,1fr) 59px 49px 35px;gap:4px;padding:0 6px}
  .no-rep .grid {grid-template-columns:minmax(0,1fr) 60px 36px}
  .row button {padding:2px}
  .row label {gap:6px}
  .top {gap:8px}
  .actions {gap:5px}
  button {padding:6px}
  .header,.row,.chosen {font-size:12px}
  output {flex-basis:100%}
  #cancel {margin-left:auto}
}
"""

_PICKER_JS = """
export default function({data, parentElement, setTriggerValue}) {
  const $ = sel => parentElement.querySelector(sel);
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const button = (text, fn, label) => {
    const btn = el("button", text);
    btn.onclick = fn;
    btn.setAttribute("aria-label", label);
    return btn;
  };
  const rows = data.rows, included = new Set(data.selected);
  const field = $("input[type=search]"), selectedOnly = $(".chosen input");
  const list = $(".list"), fmt = n => n.toLocaleString("en-GB");
  $("section").classList.toggle("no-rep", !data.rep);
  $("#by").textContent = data.by;
  $("#units").textContent = data.unit;
  $("#reps").textContent = data.rep;
  field.placeholder = "Find a group…";
  const update = () => {
    const count = [...included].reduce((n,i) => n + rows[i].n, 0);
    $("output").textContent = included.size + " of " + rows.length + " groups · "
      + fmt(count) + " " + data.unit.toLowerCase();
    $("#apply").disabled = count === 0;
  };
  const replace = indices => {
    const scroll = list.scrollTop;
    included.clear();
    indices.forEach(i => included.add(i));
    selectedOnly.checked = false;
    draw();
    list.scrollTop = scroll;
  };
  function draw() {
    const query = field.value.trim().toLowerCase();
    const matches = rows.map((r,i) => i).filter(i =>
      (!selectedOnly.checked || included.has(i)) &&
      [rows[i].label,rows[i].parent].some(s => s.toLowerCase().includes(query)));
    $("#matches").hidden = !query;
    $("#matches").disabled = matches.length === 0;
    $("#matches").onclick = () => {field.value = "";replace(matches);};
    list.replaceChildren();
    if (!matches.length) list.append(el("div", "No matching groups. Change the search or show all groups.", "empty"));
    const sections = new Map();
    for (const i of matches) {
      const key = rows[i].parent;
      if (!sections.has(key)) sections.set(key,[]);
      sections.get(key).push(i);
    }
    for (const [name, ids] of sections) {
      if (name) {
        const bar = el("div", undefined, "parent");
        const all = ids.every(i => included.has(i)), action = all ? "Remove" : "Add";
        bar.append(el("strong",name),button(action,()=>{
          ids.forEach(i=> all ? included.delete(i) : included.add(i)); draw();
        },action+" "+name),button("Only",()=>replace(ids),"Only "+name));
        list.append(bar);
      }
      for (const i of ids) {
        const r = rows[i], row = el("div",undefined,"grid row"), label = el("label");
        const box = el("input");
        box.type = "checkbox"; box.dataset.index = i; box.checked = included.has(i);
        box.onchange = () => {
          if (box.checked) included.add(i); else included.delete(i);
          if (selectedOnly.checked || name) {
            const scroll = list.scrollTop;
            draw();
            list.scrollTop = scroll;
            list.querySelector('[data-index="'+i+'"]')?.focus({preventScroll:true});
          } else update();
        };
        label.append(box);
        if (r.color) {
          const dot = el("i"); dot.style.backgroundColor = r.color; label.append(dot);
        }
        label.append(document.createTextNode(r.label));
        row.append(label,el("span",fmt(r.n)),el("span",fmt(r.rep)),
          button("Only",()=>replace([i]),"Only "+r.label));
        list.append(row);
      }
    }
    update();
  }
  $("#all").onclick = () => {field.value="";replace(rows.map((r,i) => i));};
  $("#none").onclick = () => replace([]);
  $("#invert").onclick = () => replace(rows.map((r,i)=>i).filter(i=>!included.has(i)));
  field.oninput = () => {list.scrollTop = 0;draw()};
  selectedOnly.onchange = draw;
  $("#cancel").onclick = () => setTriggerValue("selection",[]);
  $("#apply").onclick = () => setTriggerValue("selection",[...included]);
  draw();
}
"""

# Compact controls for direct changes. Retain the query and scroll offset
# in the component, and coalesce rapid clicks into one Python rerun.
_LIVE = dict(
    html="""
    <section>
      <header><span></span><button>Show all</button></header>
      <input type="search" placeholder="Find groups…" aria-label="Find groups">
      <div role="group" aria-label="Groups to plot"></div>
    </section>
    """,
    css="""
    section {font:13px Arial,sans-serif; color:#19364c}
    header {display:flex;align-items:center;justify-content:space-between;margin-bottom:5px}
    header span {font-weight:600}
    button {font:inherit;cursor:pointer;background:transparent;color:#006972;border:0;padding:4px}
    button:disabled {color:#738794;cursor:default}
    button:hover:enabled {text-decoration:underline}
    input[type=search] {background:white;width:100%;box-sizing:border-box;font:inherit;
        border:1px solid #d5e0e6;border-radius:7px;padding:8px;margin-bottom:6px;color:inherit}
    section>div {background:white;border:1px solid #dbe5e9;border-radius:8px;max-height:260px;
        overflow:auto;scrollbar-width:thin;overscroll-behavior:contain}
    article {display:flex;align-items:center;min-height:31px;border-bottom:1px solid #edf2f4;padding:0 6px}
    article:last-child {border-bottom:0}
    article:hover {background:#f1faf9}
    label {display:flex;align-items:center;gap:7px;cursor:pointer;flex:1;padding:7px 2px;overflow-wrap:anywhere}
    input[type=checkbox] {margin:0;width:15px;height:15px;accent-color:#006c74;flex-shrink:0}
    article:not(:has(:checked)) label {color:#738494}
    i {width:8px;height:8px;border-radius:50%;flex:none}
    small {color:#567084;font-size:12px;font-variant-numeric:tabular-nums}
    article button {font-size:12px;min-width:37px}
    @media (hover:hover) {
      article:not(:hover):not(:focus-within) button {position:absolute;opacity:0;pointer-events:none}
      article:hover small,article:focus-within small {display:none}
    }
    output {display:block;padding:9px;color:#516c7d}
    """,
    js="""
    export default function({data,parentElement,setTriggerValue}) {
      const root=parentElement.querySelector("section"), list=root.querySelector("div");
      const search=root.querySelector("input"), all=root.querySelector("button");
      const selected=new Set(data.selected), rows=data.rows;
      const previous=root.querySelector("label input:focus")?.dataset.index;
      search.hidden=rows.length<10;
      const summary=()=>{
        root.querySelector("header span").textContent=selected.size+" of "+rows.length+" groups";
        all.disabled=selected.size===rows.length && !search.value;
      };
      const send=()=>{
        summary();
        clearTimeout(root.pending);
        root.pending=setTimeout(()=>setTriggerValue("change",[...selected]),180);
      };
      const draw=()=>{
        const scroll=list.scrollTop;
        list.replaceChildren();
        const q=search.value.toLowerCase().trim();
        rows.forEach((r,i)=>{
          if (!r.label.toLowerCase().includes(q) && !r.parent.toLowerCase().includes(q)) return;
          const el=tag=>document.createElement(tag), row=el("article"), box=el("input"), label=el("label");
          box.type="checkbox"; box.dataset.index=i; box.checked=selected.has(i);
          box.onchange=()=>{
            if (box.checked) selected.add(i); else selected.delete(i);
            send();
          };
          label.append(box);
          if(r.color){const dot=el("i");dot.style.backgroundColor=r.color;label.append(dot)}
          label.append(document.createTextNode(r.label));
          const count=el("small"); count.textContent=r.n.toLocaleString("en-GB");
          count.title=count.textContent+" "+data.unit.toLowerCase();
          const only=el("button");only.textContent="Only";
          only.setAttribute("aria-label","Only "+r.label);
          only.onclick=()=>{selected.clear();selected.add(i);send();draw()};
          row.append(label,count,only);list.append(row);
        });
        if(!list.children.length){
          const out=document.createElement("output");out.textContent="No matching groups";list.append(out);
        }
        list.scrollTop=scroll;summary();
      };
      search.oninput=()=>{list.scrollTop=0;draw()};
      all.onclick=()=>{search.value="";rows.forEach((_,i)=>selected.add(i));send();draw()};
      draw();
      if(previous !== undefined)
        list.querySelector('[data-index="'+previous+'"]')?.focus({preventScroll:true});
    }
    """,
)


def _selected_indices(rows, groups):
    """A saved empty list means all. None means every group is switched off."""
    if groups is None:
        return []
    chosen = set(groups)
    return [i for i, r in enumerate(rows) if not chosen or r["label"] in chosen]


def _live_groups(field, rows, groups, unit):
    """The empty list means all in saved profiles. None is a temporary empty draft."""
    widget = "live_" + field

    def change():
        indices = st.session_state[widget].change
        if not isinstance(indices, list) or any(
            type(i) is not int or i < 0 or i >= len(rows) for i in indices
        ):
            return
        chosen = set(indices)
        labels = [r["label"] for i, r in enumerate(rows) if i in chosen]
        st.session_state[field] = [] if len(labels) == len(rows) else (labels or None)

    picked = _selected_indices(rows, groups)
    live_widget = st.components.v2.component("allos_live_groups", **_LIVE)
    live_widget(
        data=dict(rows=rows, selected=picked, unit=unit), key=widget, on_change_change=change
    )


def _group_rows(obs, mask, group, labels, replicate, *, parent=None, colors=None):
    """Count cells and distinct replicates after metadata filters, before group selection."""
    frame = obs.loc[mask]
    grouped = frame.groupby(group, observed=True, sort=False)
    sizes = {str(k): int(n) for k, n in grouped.size().items()}
    reps = {str(k): int(n) for k, n in grouped[replicate].nunique().items()} if replicate else {}
    parents = {}
    if parent and parent != group and parent in obs:
        # Only assign a parent when every labelled row agrees.
        for child, values in obs.groupby(group, observed=True, sort=False)[parent].unique().items():
            valid = [str(x) for x in values if not pd.isna(x)]
            if len(valid) == 1:
                parents[str(child)] = valid[0]
    return [
        dict(
            label=label,
            n=sizes.get(label, 0),
            rep=reps.get(label, 0),
            parent=parents.get(label, ""),
            color=(colors or {}).get(label, ""),
        )
        for label in labels
    ]


def _selection(rows, indices):
    """Validate the browser draft and restore the data's group order."""
    if (
        not isinstance(indices, list)
        or not indices
        or any(type(i) is not int or i < 0 or i >= len(rows) for i in indices)
    ):
        raise ValueError("Select one or more groups.")
    chosen = set(indices)
    if not any(rows[i]["n"] for i in chosen):
        raise ValueError("No matching observations. Adjust the filters.")
    if len(chosen) == len(rows):
        return []
    return [row["label"] for i, row in enumerate(rows) if i in chosen]


@st.dialog("Choose groups", width="medium")
def _group_dialog(key, rows, selected, title, unit, replicate_label):
    st.caption(
        "Start with **Only**, then tick the groups to compare. Counts include the current filters."
    )
    indices = _selected_indices(rows, selected)
    picker = st.components.v2.component(
        "allos_group_picker", html=_PICKER_HTML, css=_PICKER_CSS, js=_PICKER_JS
    )
    event = picker(
        data=dict(rows=rows, selected=indices, by=title, unit=unit, rep=replicate_label),
        key="picker_" + key,
        on_selection_change=lambda: None,
    )
    if event.selection is None:
        return
    if event.selection != []:
        try:
            st.session_state[key] = _selection(rows, event.selection)
        except ValueError as error:
            st.warning(str(error))
            return
    st.rerun()
