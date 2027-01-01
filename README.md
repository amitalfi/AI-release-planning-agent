# AI Release Planning Agent

Can a team finish a software release by its deadline? This Streamlit app compares development and QA capacity with estimated effort, builds a daily schedule and shows which scope changes can bring the release back on time. The product manager makes the final decision.

[Open the live release planner](https://release-planner-amitalfi.streamlit.app/)

## Try the planning flow

1. **Team & timeline** — enter dates, availability, vacations, time on other projects and a focus factor. The calendar accounts for Israeli working days and holidays.
2. **Scope** — enter business value, must-have features and development and QA estimates for each work stream.
3. **Analysis** — inspect capacity, priority calculations and the schedule. Compare alternatives and test deferrals or additional staffing on a copy of the plan.
4. **Ask the agent** — with an Anthropic API key, ask a what-if question in plain language. Without a key, use the simulation form and the template summary.

Start with an empty plan or load the clinic example. In that example, the initial schedule runs 24 working days late. Deferring online deposit payment brings it back on time while retaining 17 of 26 business-value points.

## How the numbers work

The Python engine computes capacity per person and day. A stream moves to QA after its development finishes, so spare capacity alone cannot guarantee on-time delivery. The priority score is business value divided by total development and QA person-days, scaled to 100 person-days. The search respects must-have features and reports limits when it cannot exhaust the alternatives.

The optional language model selects tools and explains computed results. It can misinterpret a request. Review the selected changes before making a release decision. Use fictional data in shared demos, since online requests can send scenario details to the model provider.

## Run locally

Use Python 3.11 or newer in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For optional AI features, configure `ANTHROPIC_API_KEY` through environment variables or Streamlit secrets. Keep credentials out of Git.

## Tests

```bash
python -m pytest -q
```

Tests cover scheduling, input validation, scenarios, navigation and agent behavior with a simulated client. They do not evaluate a live model.

## Deployment

Streamlit Community Cloud runs `streamlit_app.py` from `main` for the public demo. That entry point runs the same `app.py` as the original deployment. Publish tested changes through this repository. Use Git history to revert a release if needed.
