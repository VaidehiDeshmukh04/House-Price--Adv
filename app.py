import os
import pickle

import pandas as pd
from flask import Flask, Response, jsonify, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load the trained Linear Regression model once at start-up
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "linear.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = [
    "Square_Footage", "Num_Bedrooms", "Num_Bathrooms", "Year_Built",
    "Lot_Size", "Garage_Size", "Neighborhood_Quality",
]

# (min, max, must_be_whole_number) - generous sanity limits, not training limits
LIMITS = {
    "Square_Footage":       (100, 20000, False),
    "Num_Bedrooms":         (1, 10, True),
    "Num_Bathrooms":        (1, 10, True),
    "Year_Built":           (1800, 2035, True),
    "Lot_Size":             (0.01, 100, False),
    "Garage_Size":          (0, 6, True),
    "Neighborhood_Quality": (1, 10, True),
}


def parse_payload(data):
    row = {}
    for name in FEATURES:
        try:
            value = float(data[name])
        except (KeyError, TypeError, ValueError):
            raise ValueError("Please fill in every field with a valid number.")
        lo, hi, whole = LIMITS[name]
        label = name.replace("_", " ")
        if not lo <= value <= hi:
            raise ValueError(f"{label} must be between {lo:g} and {hi:g}.")
        if whole and value != int(value):
            raise ValueError(f"{label} must be a whole number.")
        row[name] = value
    return row


@app.route("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        row = parse_payload(request.get_json(force=True, silent=True) or {})
    except ValueError as err:
        return jsonify(error=str(err)), 400

    X = pd.DataFrame([row], columns=FEATURES)
    price = float(model.predict(X)[0])

    if price <= 0:
        return jsonify(error="These values are outside the range the model can price reliably. "
                             "Try more typical values."), 422

    return jsonify(
        price=round(price),
        per_sqft=round(price / row["Square_Footage"], 2),
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


# ---------------------------------------------------------------------------
# Front-end (single page, served as-is)
# ---------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HomeWorth – House Price Estimator</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Familjen+Grotesk:wght@500;600;700&family=Figtree:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root{
    --blue:#0E2B45; --blue-2:#17405F; --line-blue:rgba(255,255,255,.07);
    --paper:#F3F5F7; --card:#FFFFFF; --line:#DDE3E9; --text:#17212B; --muted:#5F6C79;
    --accent:#F26B38; --accent-dark:#C9501F; --ok:#127A62;
    --radius:16px;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Figtree',system-ui,sans-serif;color:var(--text);background:var(--paper);min-height:100vh}

  /* ---------- blueprint hero ---------- */
  .hero{
    background-color:var(--blue);color:#fff;padding:56px 24px 120px;
    background-image:
      linear-gradient(var(--line-blue) 1px, transparent 1px),
      linear-gradient(90deg, var(--line-blue) 1px, transparent 1px);
    background-size:32px 32px;
    position:relative;overflow:hidden;
  }
  .hero::after{ /* house outline */
    content:"";position:absolute;right:max(24px,6vw);bottom:30px;width:230px;height:150px;opacity:.9;
    background:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 230 150' fill='none' stroke='%23F26B38' stroke-width='2.5' stroke-linejoin='round' stroke-linecap='round'><path d='M10 70 L115 10 L220 70'/><path d='M30 60 V140 H200 V60'/><rect x='95' y='90' width='40' height='50'/><rect x='48' y='78' width='28' height='26'/><rect x='154' y='78' width='28' height='26'/><path d='M170 28 V48 M170 28 H188 V58'/></svg>") no-repeat center/contain;
  }
  .wrap{max-width:1080px;margin:0 auto}
  .brand{font-family:'Familjen Grotesk',sans-serif;font-weight:700;font-size:18px;letter-spacing:.01em;display:flex;align-items:center;gap:10px}
  .brand i{width:28px;height:28px;border-radius:7px;background:var(--accent);display:grid;place-items:center;font-style:normal}
  h1{font-family:'Familjen Grotesk',sans-serif;font-weight:700;font-size:clamp(34px,5.4vw,58px);line-height:1.02;letter-spacing:-.025em;margin:44px 0 14px;max-width:15ch}
  .lede{color:#B9CADB;max-width:46ch;line-height:1.55;font-size:17px}

  /* ---------- layout ---------- */
  .layout{max-width:1080px;margin:-72px auto 60px;padding:0 20px;display:grid;grid-template-columns:1fr 340px;gap:22px;align-items:start}
  .card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);padding:28px;box-shadow:0 12px 30px -18px rgba(14,43,69,.35)}
  h2{font-family:'Familjen Grotesk',sans-serif;font-size:21px;font-weight:600;margin-bottom:4px}
  .sub{color:var(--muted);font-size:14.5px;margin-bottom:22px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:20px 22px}
  .full{grid-column:1/-1}
  .field label{display:flex;justify-content:space-between;align-items:baseline;font-size:14px;font-weight:600;margin-bottom:8px}
  .field label small{font-weight:400;color:var(--muted)}
  .val{font-family:'Familjen Grotesk',sans-serif;font-size:17px;color:var(--blue-2)}

  input[type=number]{
    font:inherit;width:100%;padding:12px 14px;border:1.5px solid var(--line);border-radius:10px;background:#FAFBFC;color:var(--text);
    transition:border-color .15s, box-shadow .15s}
  input[type=number]:hover{border-color:#BCC6D0}
  input:focus-visible,button:focus-visible{outline:3px solid rgba(242,107,56,.45);outline-offset:1px;border-color:var(--accent)}

  /* stepper */
  .stepper{display:flex;align-items:center;border:1.5px solid var(--line);border-radius:10px;background:#FAFBFC;overflow:hidden}
  .stepper button{width:46px;height:46px;border:0;background:none;font-size:20px;color:var(--blue-2);cursor:pointer}
  .stepper button:hover{background:#EEF2F6}
  .stepper output{flex:1;text-align:center;font-family:'Familjen Grotesk',sans-serif;font-size:18px;font-weight:600}

  /* range */
  input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:6px;border-radius:99px;background:var(--line);outline-offset:6px;margin:10px 0 2px}
  input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:22px;height:22px;border-radius:50%;background:var(--accent);border:3px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,.35);cursor:pointer}
  input[type=range]::-moz-range-thumb{width:18px;height:18px;border-radius:50%;background:var(--accent);border:3px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,.35);cursor:pointer}
  .ticks{display:flex;justify-content:space-between;font-size:12px;color:var(--muted)}

  .go{width:100%;margin-top:26px;padding:16px;border:0;border-radius:12px;background:var(--accent);color:#fff;font:600 17px 'Familjen Grotesk',sans-serif;cursor:pointer;transition:background .15s, transform .1s}
  .go:hover{background:var(--accent-dark)} .go:active{transform:translateY(1px)} .go[disabled]{opacity:.6;cursor:wait}
  .error{display:none;margin-top:14px;padding:12px 14px;border-radius:10px;background:#FCE6E1;color:#8A2A18;font-size:14.5px}
  .error.show{display:block}

  /* ---------- result ---------- */
  .result{position:sticky;top:20px;background:var(--blue);color:#fff;border-radius:var(--radius);padding:28px;overflow:hidden;
    background-image:linear-gradient(var(--line-blue) 1px, transparent 1px),linear-gradient(90deg, var(--line-blue) 1px, transparent 1px);background-size:24px 24px}
  .result .k{color:#9FB6CC;font-size:14px}
  .price{font-family:'Familjen Grotesk',sans-serif;font-weight:700;font-size:clamp(38px,4.4vw,50px);letter-spacing:-.02em;line-height:1.05;margin:8px 0 18px;word-break:break-word}
  .price.empty{color:#5F7C97}
  .stat{display:flex;justify-content:space-between;border-top:1px solid rgba(255,255,255,.14);padding:12px 0;font-size:15px}
  .stat span:first-child{color:#9FB6CC}
  .note{margin-top:14px;font-size:12.5px;color:#8DA6BF;line-height:1.5}
  .result.flash .price{animation:flash .6s ease}
  @keyframes flash{from{color:var(--accent);transform:translateY(4px)}to{color:#fff;transform:none}}

  @media (max-width:900px){
    .layout{grid-template-columns:1fr}
    .result{position:static;order:-1}
    .hero::after{display:none}
  }
  @media (max-width:560px){ .grid{grid-template-columns:1fr} .card{padding:22px 18px} }
  @media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>

<header class="hero">
  <div class="wrap">
    <div class="brand"><i>⌂</i> HomeWorth</div>
    <h1>What is this house worth?</h1>
    <p class="lede">Describe the property and a linear-regression model trained on housing data will estimate its market price.</p>
  </div>
</header>

<div class="layout">
  <form class="card" id="form" novalidate>
    <h2>Property details</h2>
    <p class="sub">Adjust the values, then press the button to get an estimate.</p>

    <div class="grid">
      <div class="field">
        <label for="Square_Footage">Living area <small>sq ft</small></label>
        <input type="number" id="Square_Footage" name="Square_Footage" value="2000" min="100" step="10" inputmode="numeric">
      </div>

      <div class="field">
        <label for="Year_Built">Year built</label>
        <input type="number" id="Year_Built" name="Year_Built" value="2000" min="1800" max="2035" step="1" inputmode="numeric">
      </div>

      <div class="field">
        <label for="Lot_Size">Lot size <small>acres</small></label>
        <input type="number" id="Lot_Size" name="Lot_Size" value="1.5" min="0.01" step="0.1" inputmode="decimal">
      </div>

      <div class="field">
        <label>Garage <small>cars</small></label>
        <div class="stepper" data-name="Garage_Size" data-min="0" data-max="6">
          <button type="button" data-d="-1" aria-label="Decrease garage size">−</button>
          <output>1</output>
          <button type="button" data-d="1" aria-label="Increase garage size">+</button>
        </div>
      </div>

      <div class="field">
        <label>Bedrooms</label>
        <div class="stepper" data-name="Num_Bedrooms" data-min="1" data-max="10">
          <button type="button" data-d="-1" aria-label="Fewer bedrooms">−</button>
          <output>3</output>
          <button type="button" data-d="1" aria-label="More bedrooms">+</button>
        </div>
      </div>

      <div class="field">
        <label>Bathrooms</label>
        <div class="stepper" data-name="Num_Bathrooms" data-min="1" data-max="10">
          <button type="button" data-d="-1" aria-label="Fewer bathrooms">−</button>
          <output>2</output>
          <button type="button" data-d="1" aria-label="More bathrooms">+</button>
        </div>
      </div>

      <div class="field full">
        <label for="Neighborhood_Quality">Neighborhood quality <span class="val" id="nqVal">5</span></label>
        <input type="range" id="Neighborhood_Quality" name="Neighborhood_Quality" min="1" max="10" step="1" value="5">
        <div class="ticks"><span>1 · Poor</span><span>10 · Excellent</span></div>
      </div>
    </div>

    <button class="go" type="submit" id="go">Estimate price</button>
    <div class="error" id="err" role="alert"></div>
  </form>

  <aside class="result" id="result" aria-live="polite">
    <div class="k">Estimated price</div>
    <div class="price empty" id="price">$ —</div>
    <div class="stat"><span>Price per sq ft</span><strong id="psf">—</strong></div>
    <div class="stat"><span>Living area</span><strong id="areaOut">—</strong></div>
    <p class="note">An estimate from a statistical model, not a professional appraisal.</p>
  </aside>
</div>

<script>
const form = document.getElementById('form');
const go = document.getElementById('go');
const err = document.getElementById('err');
const result = document.getElementById('result');
const usd = new Intl.NumberFormat('en-US', {style:'currency', currency:'USD', maximumFractionDigits:0});

// steppers
document.querySelectorAll('.stepper').forEach(s => {
  const out = s.querySelector('output');
  const min = +s.dataset.min, max = +s.dataset.max;
  s.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    out.textContent = Math.min(max, Math.max(min, +out.textContent + +b.dataset.d));
  });
});

// quality slider
const nq = document.getElementById('Neighborhood_Quality');
nq.addEventListener('input', () => document.getElementById('nqVal').textContent = nq.value);

form.addEventListener('submit', async e => {
  e.preventDefault();
  err.classList.remove('show');

  const payload = {};
  new FormData(form).forEach((v, k) => payload[k] = v);
  document.querySelectorAll('.stepper').forEach(s => payload[s.dataset.name] = s.querySelector('output').textContent);

  go.disabled = true; go.textContent = 'Estimating…';
  try {
    const res = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || 'Something went wrong.');

    const p = document.getElementById('price');
    p.textContent = usd.format(d.price); p.classList.remove('empty');
    document.getElementById('psf').textContent = '$' + d.per_sqft.toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2});
    document.getElementById('areaOut').textContent = Number(payload.Square_Footage).toLocaleString('en-US') + ' sq ft';
    result.classList.remove('flash'); void result.offsetWidth; result.classList.add('flash');
    if (window.innerWidth <= 900) result.scrollIntoView({behavior:'smooth', block:'start'});
  } catch (ex) {
    err.textContent = ex.message; err.classList.add('show');
  } finally {
    go.disabled = false; go.textContent = 'Estimate price';
  }
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
