import os
from html import escape
from pathlib import Path

import gradio as gr
import pandas as pd
from model import SLOTS, TYPES, predict, train

HERE = Path(__file__).parent
MODELS, METRICS = train()
OTHER = -1
OTHER_LABEL = "Other place in India (type below)"

# ----------------------------------------------------------------- styling
CSS = """
.gradio-container{max-width:860px !important;margin:auto !important;background:#FFF8F0 !important}
footer{display:none !important}
span[data-testid="block-info"]{background:transparent !important;color:#8A6F5A !important;
padding:0 !important;font-size:12px !important;font-weight:400 !important}
.sq-top{background:#fff;border:1px solid #F3E3D3;border-radius:14px;padding:14px 18px;
display:flex;align-items:center;gap:12px}
.sq-logo{width:38px;height:38px;border-radius:10px;background:#EA6A2A;display:flex;
align-items:center;justify-content:center;flex:none}
.sq-title{font-size:18px;font-weight:600;color:#3B2A1E;line-height:1.2}
.sq-sub{font-size:13px;color:#8A6F5A}
.sq-steps{display:flex;gap:8px;margin:2px 0 4px}
.sq-steps span{flex:1;text-align:center;font-size:13px;padding:8px 0;border-radius:10px;
background:#FFEBDB;color:#8A6F5A}
.sq-steps span.on{background:#EA6A2A;color:#fff;font-weight:600}
.sq-card{background:#fff !important;border:1px solid #F3E3D3 !important;
border-radius:14px !important;padding:18px !important;gap:12px !important}
.sq-h{font-size:16px;font-weight:600;color:#3B2A1E;margin:0}
.sq-seg .wrap{display:flex !important;gap:0 !important;background:#FFEBDB;
border-radius:10px;padding:3px;flex-wrap:nowrap !important}
.sq-seg label{flex:1;justify-content:center;background:transparent !important;
border:0 !important;box-shadow:none !important;color:#8A6F5A;border-radius:8px !important}
.sq-seg label.selected{background:#fff !important;color:#C9561B !important;
font-weight:600;box-shadow:0 0 0 1px #F3E3D3 !important}
.sq-seg input[type=radio]{display:none !important}
.sq-place{display:flex;gap:10px;align-items:center;background:#FFF8F0;
border:1px solid #F3E3D3;border-radius:10px;padding:10px 12px;color:#3B2A1E;font-size:14px}
.sq-place small{color:#8A6F5A;font-size:12px}
.sq-hero{background:#fff;border:1px solid #F3E3D3;border-radius:14px;padding:20px;
text-align:center}
.sq-hero .lbl{font-size:13px;color:#8A6F5A}
.sq-hero .big{font-size:52px;font-weight:600;color:#EA6A2A;line-height:1.1}
.sq-hero .rng{font-size:14px;color:#3B2A1E;margin:2px 0 12px}
.sq-hero .where{font-size:13px;color:#8A6F5A;margin-top:10px}
.sq-dots{display:flex;gap:6px;justify-content:center;flex-wrap:wrap}
.sq-dot{width:16px;height:16px;border-radius:50%;background:#EA6A2A}
.sq-box{background:#fff;border:1px solid #F3E3D3;border-radius:14px;padding:14px 16px;
margin-top:10px}
.sq-box h4{margin:0 0 4px;font-size:14px;font-weight:600;color:#3B2A1E}
.sq-box p{margin:0 0 10px;font-size:13px;color:#8A6F5A}
.sq-row{display:flex;align-items:center;gap:10px;margin-bottom:7px;font-size:13px;color:#8A6F5A}
.sq-row .lab{width:78px}.sq-row .val{width:60px;text-align:right;color:#3B2A1E}
.sq-row .bg{flex:1;height:16px;background:#FFEBDB;border-radius:5px}
.sq-row .fg{height:16px;border-radius:5px;background:#F8C4A3}
.sq-row .fg.on{background:#EA6A2A}
.sq-warn{display:flex;gap:8px;background:#FFF3DC;border:1px solid #F5CE8A;
border-radius:10px;padding:10px 12px;font-size:13px;color:#6B4A0F;line-height:1.5;margin-top:10px}
.sq-tag{display:inline-block;font-size:11px;padding:2px 10px;border-radius:10px;
background:#FFEBDB;color:#C9561B}
.sq-footer{text-align:center;font-size:12px;color:#8A6F5A;padding:8px}
"""

LOGO = ('<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" '
        'stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/>'
        '<path d="M12 7v5l3 2"/></svg>')
PIN = ('<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#EA6A2A" '
       'stroke-width="2" stroke-linecap="round" style="flex:none"><path d="M12 21s-7-6.2-7'
       '-11a7 7 0 0114 0c0 4.8-7 11-7 11z"/><circle cx="12" cy="10" r="2.5"/></svg>')
INFO = ('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#6B4A0F" '
        'stroke-width="2" stroke-linecap="round" style="flex:none;margin-top:1px">'
        '<circle cx="12" cy="12" r="9"/><path d="M12 8h.01M11 12h1v4h1"/></svg>')

HEADER = (f'<div class="sq-top"><div class="sq-logo">{LOGO}</div><div>'
          '<div class="sq-title">Smart Queue Predictor</div>'
          '<div class="sq-sub">Know your waiting time before you leave home</div></div></div>')
WARN = (f'<div class="sq-warn">{INFO}<span>Estimates come from a model trained on '
        'simulated queues, so they are not real measurements. Counter numbers for '
        'most places are also estimates.</span></div>')
FOOTER = ('<div class="sq-footer">Developed by Viza Alluri Nitheesha Reddy, '
          'ACSE, VFSTR University</div>')

# Keep the page in light mode so the design looks the same everywhere
FORCE_LIGHT = """() => {
  document.body.classList.remove('dark');
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light');
    window.location.replace(u.toString());
  }
}"""

STEP_NAMES = ["1 Place", "2 Details", "3 Result"]


def stepper(step):
    return ('<div class="sq-steps">' + "".join(
        f'<span class="{"on" if i == step else ""}">{n}</span>'
        for i, n in enumerate(STEP_NAMES)) + "</div>")


# -------------------------------------------------------------------- data
def load_places():
    """Combine places.csv (hand-made) with the big Andhra Pradesh lists."""
    mine = pd.read_csv(HERE / "places.csv").rename(
        columns={"org": "type", "area": "town"})
    mine["district"] = "Guntur"
    mine["ifsc"] = ""
    mine["mine"] = True
    frames = [mine]
    for f in ("banks_ap.csv", "hospitals_ap.csv", "colleges_ap.csv"):
        path = HERE / f
        if path.exists():
            d = pd.read_csv(path)
            d["mine"] = False
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    for col in ("type", "name", "district", "town", "ifsc", "verified"):
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["counters"] = (pd.to_numeric(df["counters"], errors="coerce")
                      .fillna(3).clip(1, 50).astype(int))
    df = df[(df["type"].isin(TYPES)) & (df["name"] != "")]
    df = df.drop_duplicates(subset=["type", "name", "district", "town", "ifsc"])
    df = df.sort_values(["mine", "name"], ascending=[False, True])
    return df.reset_index(drop=True)


PLACES = load_places()


def district_choices(org):
    return sorted(d for d in PLACES.loc[PLACES["type"] == org, "district"].unique() if d)


def default_district(org):
    ds = district_choices(org)
    if not ds:
        return None
    return "Guntur" if "Guntur" in ds else ds[0]


def place_choices(org, district):
    rows = PLACES[(PLACES["type"] == org) & (PLACES["district"] == district)]
    out = []
    for i, r in rows.iterrows():
        label = f"{r['name']} ({r['town']})" if r["town"] else r["name"]
        if r["ifsc"]:
            label += f" [{r['ifsc']}]"
        out.append((label, int(i)))
    return out + [(OTHER_LABEL, OTHER)]


# ------------------------------------------------------------------ events
def on_org(org):
    d = default_district(org)
    choices = place_choices(org, d)
    return (gr.update(choices=district_choices(org), value=d),
            gr.update(choices=choices, value=choices[0][1]))


def on_district(org, district):
    choices = place_choices(org, district)
    return gr.update(choices=choices, value=choices[0][1])


def on_place(org, idx):
    """Show the place card and set the slider to this place's counters."""
    if idx is None or idx == OTHER:
        return (gr.update(visible=True), gr.update(visible=True),
                gr.update(maximum=50, value=3),
                f'<div class="sq-place">{PIN}<div>Other place<br><small>Enter the '
                'place name, city and number of open counters yourself.</small></div>'
                '</div>')
    row = PLACES.loc[int(idx)]
    total = int(row["counters"])
    where = ", ".join(x for x in (row["town"], row["district"]) if x)
    tag = "" if row["verified"] == "yes" else " &middot; counter number is an estimate"
    html = (f'<div class="sq-place">{PIN}<div><b>{escape(row["name"])}</b><br>'
            f'<small>{escape(where)}<br>{total} counters{tag}</small></div></div>')
    return (gr.update(visible=False), gr.update(visible=False),
            gr.update(maximum=total, value=total), html)


def show(step):
    return [gr.update(visible=(i == step)) for i in range(3)] + [stepper(step)]


def bar_rows(rows, now_value):
    biggest = max(m for _, m, _ in rows) or 1.0
    out = ""
    for label, m, highlight in rows:
        cls = "fg on" if highlight else "fg"
        out += (f'<div class="sq-row"><span class="lab">{label}</span><div class="bg">'
                f'<div class="{cls}" style="width:{max(m / biggest * 100, 4):.0f}%"></div>'
                f'</div><span class="val">{m:.0f} min</span></div>')
    return out


def estimate(org, place, other_name, other_city, slot, people, counters, service):
    if not org or not slot:
        raise gr.Error("Choose an organisation type and a time slot.")
    counters, people = int(counters), int(people)
    low, mid, high = predict(MODELS, org, slot, people, counters, service)

    # Where the person is going
    if place is None or place == OTHER:
        name = ", ".join(x for x in (other_name, other_city) if x) or "your place"
    else:
        r = PLACES.loc[int(place)]
        name = ", ".join(x for x in (r["name"], r["town"]) if x)

    # Extra counters
    rows = [(c, predict(MODELS, org, slot, people, c, service)[1])
            for c in range(counters, min(counters + 3, 50) + 1)]
    saving = rows[0][1] - rows[-1][1]
    more = rows[-1][0] - counters
    if more > 0 and saving >= 1:
        counter_text = (f"Opening {more} more counter{'s' if more > 1 else ''} "
                        f"could save about {saving:.0f} minutes.")
    else:
        counter_text = "Opening more counters would not change much here."
    counter_bars = bar_rows(
        [(f"{c} (now)" if c == counters else str(c), m, c == counters)
         for c, m in rows], rows[0][1])

    # Best time to visit
    times = {s: predict(MODELS, org, s, people, counters, service)[1] for s in SLOTS}
    best = min(times, key=times.get)
    if best == slot:
        slot_text = f"{best} is the quietest time of day for this queue."
    else:
        slot_text = (f"{best} could be about {times[slot] - times[best]:.0f} minutes "
                     "shorter than your chosen slot.")
    slot_bars = bar_rows([(s, m, s == best) for s, m in times.items()], times[slot])

    dots = "".join('<span class="sq-dot"></span>' for _ in range(min(counters, 12)))
    if counters > 12:
        dots += f'<span style="font-size:13px;color:#8A6F5A">+{counters - 12}</span>'

    return (
        '<div class="sq-hero"><div class="lbl">Your estimated wait</div>'
        f'<div class="big">{mid:.0f} min</div>'
        f'<div class="rng">Likely between {low:.0f} and {high:.0f} minutes</div>'
        f'<div class="sq-dots">{dots}</div>'
        f'<div class="where">{people} people ahead, {counters} counter'
        f'{"s" if counters != 1 else ""} open<br>{escape(name)}</div>'
        '<div style="margin-top:10px"><span class="sq-tag">Estimate only, not a '
        'guarantee</span></div></div>'
        f'<div class="sq-box"><h4>{counter_text}</h4><p>If extra counters were '
        f'added</p>{counter_bars}</div>'
        f'<div class="sq-box"><h4>{slot_text}</h4><p>Best time to visit</p>'
        f'{slot_bars}</div>'
    ), *show(2)


# ---------------------------------------------------------------------- UI
START_ORG = "Hospital"
START_DISTRICT = default_district(START_ORG)
START_PLACES = place_choices(START_ORG, START_DISTRICT)

theme = gr.themes.Soft(primary_hue="orange", neutral_hue="stone").set(
    body_background_fill="#FFF8F0",
    block_background_fill="#FFFFFF",
    block_border_width="0px",
    block_title_background_fill="transparent",
    block_title_text_color="#8A6F5A",
    block_title_text_size="12px",
    block_title_padding="0",
    block_title_text_weight="400",
    block_label_background_fill="transparent",
    block_label_text_color="#8A6F5A",
    block_label_text_size="12px",
    button_primary_background_fill="#EA6A2A",
    button_primary_background_fill_hover="#C9561B",
    button_primary_text_color="#FFFFFF",
    slider_color="#EA6A2A",
)

with gr.Blocks(title="Smart Queue Predictor") as demo:
    gr.HTML(HEADER)
    with gr.Tab("Predict"):
        steps_bar = gr.HTML(stepper(0))

        # Step 1: choose the place
        with gr.Column(elem_classes="sq-card") as step1:
            gr.HTML('<p class="sq-h">Where are you going?</p>')
            org = gr.Radio(list(TYPES), value=START_ORG, label="Organisation",
                           elem_classes="sq-seg")
            district = gr.Dropdown(district_choices(START_ORG), value=START_DISTRICT,
                                   label="District")
            place = gr.Dropdown(START_PLACES, value=START_PLACES[0][1],
                                label="Place (type to search)", filterable=True)
            other_name = gr.Textbox(label="Place name", visible=False)
            other_city = gr.Textbox(label="City", visible=False)
            info = gr.HTML()
            next_btn = gr.Button("Next: queue details", variant="primary")

        # Step 2: queue details
        with gr.Column(elem_classes="sq-card", visible=False) as step2:
            gr.HTML('<p class="sq-h">What does the queue look like?</p>')
            slot = gr.Radio(list(SLOTS), value="Morning", label="Time slot",
                            elem_classes="sq-seg")
            people = gr.Slider(0, 500, value=20, step=1, label="People ahead of you")
            counters = gr.Slider(1, 50, value=3, step=1, label="Open counters now")
            service = gr.Slider(1, 20, value=5, step=1,
                                label="Average service time (minutes)")
            with gr.Row():
                back_btn = gr.Button("Back")
                go_btn = gr.Button("Estimate waiting time", variant="primary")

        # Step 3: result
        with gr.Column(visible=False) as step3:
            result = gr.HTML()
            gr.HTML(WARN)
            with gr.Row():
                edit_btn = gr.Button("Change queue details")
                again_btn = gr.Button("Check another place", variant="primary")

        cols = [step1, step2, step3, steps_bar]
        org.change(on_org, org, [district, place])
        district.change(on_district, [org, district], place)
        place.change(on_place, [org, place], [other_name, other_city, counters, info])
        demo.load(on_place, [org, place], [other_name, other_city, counters, info])
        next_btn.click(lambda: show(1), None, cols)
        back_btn.click(lambda: show(0), None, cols)
        edit_btn.click(lambda: show(1), None, cols)
        again_btn.click(lambda: show(0), None, cols)
        go_btn.click(estimate,
                     [org, place, other_name, other_city, slot, people, counters, service],
                     [result] + cols, api_name="predict")
    with gr.Tab("Model performance"):
        gr.Markdown(
            f"Tested on 1,200 simulated queues the model did not train on.\n\n"
            f"| Method | Average error (minutes) |\n|---|---|\n"
            f"| Simple queue formula | {METRICS['formula_mae']:.2f} |\n"
            f"| Gradient boosting model | {METRICS['model_mae']:.2f} |\n\n"
            f"The likely range contained the true wait in "
            f"{METRICS['coverage']:.0%} of test cases (target 80%).\n\n"
            "Limitation: the data is simulated, so these results do not show "
            "real-world accuracy.")
    with gr.Tab("About"):
        gr.Markdown(
            "### How it works\n"
            "1. A simulator creates thousands of queues with random service times and "
            "several counters.\n"
            "2. The simple formula *people ahead x service time / counters* gives a "
            "baseline.\n"
            "3. A gradient boosting model learns the correction to that baseline.\n"
            "4. Extra models and a calibration step give the likely range.\n\n"
            "### Data\n"
            "Place lists cover Andhra Pradesh: bank branches, hospitals and colleges, "
            "plus a small hand-checked list for Guntur and Vadlamudi. For other "
            "places, choose *Other place in India* and enter the details yourself.\n\n"
            "### Limitations\n"
            "- Training data is simulated, so real-world accuracy is unknown.\n"
            "- Time-slot and organisation effects are assumptions.\n"
            "- Counter numbers for most places are estimates.\n"
            "- You must enter the people ahead and the service time; the app cannot "
            "see the real queue.")
    gr.HTML(FOOTER)
    demo.load(None, None, None, js=FORCE_LIGHT)

if __name__ == "__main__":
    # Render gives the port in the PORT variable; locally it stays 7860
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                theme=theme, css=CSS)