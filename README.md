# Handrail: a fall review for older adults and their families (version 4)

This is the fourth version of my DESIGNTK 530 final project. The search over 57,209 NEISS 2024 older-adult fall notes, the nine-step agent, the two machine learning models, and the benchmark come from version 1. The search, the models, and the safety checks are unchanged. What changed is who the app is for, what it is called, and how a person moves through it. The app is now called **Handrail** (it was the Fall Case Review Assistant). The tagline is "Support to hold onto after a fall."

Version 1 and the full write-up (benchmark results and the portfolio) are in the main repository: **[link to main repo]**.

## Who it is for now
I narrowed the app to **people at home**: a family member or caregiver, or an older adult who fell. There is now one audience and one way in, so there is no role question and no separate home screen. The first screen explains what a "case" is and asks when the fall happened. Demo Day feedback said to condense the user base and that the app fit home use better. People at home, including families who may not have the money for facility care, have less clinical background and gain the most from seeing real cases and a checklist. I took the facility option and the role choice out of the interface. Because everyone now sees the same screens, the past-admission numbers show for everyone, in plain words ("54 in 100 were admitted to the hospital") with a line saying they describe past visits and do not predict anything. The code for it is still in `agent.py`, so the pipeline the benchmark tested is intact. Facility staff, and families whose relative fell inside a facility ("questions to ask the care team"), are listed as next steps.

## What changed after feedback
| Feedback | What I did |
|---|---|
| Program director: think about what the user walks away with | Every search ends with a **one-page review brief**. It has the user's own words, when the fall happened, what the similar cases show, the items they ticked, their notes, past outcomes, and the cases used. It downloads as an HTML page or as text. |
| Program director: use the fall prevention handout | A **Make home safer** checklist paraphrases the CDC home fall prevention checklist (STEADI) and puts first the sections the matched cases mention most. |
| Program director: use K-Means for "high-risk" | Story groups say whether their past admission rate is **higher than, lower than, or close to** the average. I did not call them high risk, because the groups come from wording and only loosely track admission. |
| Demo Day: narrow the audience | One audience (people at home) instead of three roles, and a new name and first screen to match (see above). |
| My own addition, tied to the hurried-user feedback: a person who just fell should not be reading cards | The first question is **when the fall happened**. For a fall in the last few hours, or if the person is not sure, the app asks whether everyone is okay. If someone is hurt it shows a full-screen "Get help now" card with a Call 911 link and nothing else. If everyone is okay it lists signs that can show up hours later. The red-flag word check still runs on whatever the user types. |
| Demo Day: let people choose prevention or cases first | After the description the user picks **Make home safer** or **See similar cases**. Whichever comes first, the other is next, and both end in the brief. |
| Demo Day: users may not know what C1, C2 mean in the brief | The brief now says **Case 1, Case 2** and includes a short key that explains the numbers and the NEISS record number. |
| Demo Day: it was easy to miss that the case had changed | The case card slides in when you press Next or Previous, and the "Case 2 of 5" label stays fixed. |
| Demo Day: an accidental tap should not lose someone's place, for example with a tremor | A check in progress is kept. The first screen, Saved and More each show a **Continue where you left off** button, and **Start over** is the only way to clear it. |
| Demo Day: the brief should be easier to scan | Every section of the brief is its own card, on screen and in the download. |
| Demo Day: hurried or anxious users | I tested the red-flag word rules on 20 short, hurried phrases (missing apostrophes, "hed", "not moving", "head bleeding"). The first version matched only 10 of 20. I loosened the rules and now they match 20 of 20, and the 37 benchmark cases give the same flags as before. Run it with `python benchmark/check_redflags.py`. |
| Demo Day: make it easier to take in, and think about hurried or anxious users | Results are now three icon cards ("3 of 5 happened at night"), then one case at a time with Previous and Next. The original note, the story-group comparison, and the step-by-step trace sit behind taps. The urgent notice and the recency check come before any reading. |

The search, the models, and the safety checks did not change. One line did: the description of who the AI is writing for in the summary prompt (`AUDIENCES["family"]` in `agent.py`) now says one at-home audience, in plain and calm wording. The new screens are code only and make no extra AI calls.

## Run it
```
pip install -r requirements.txt
# add your key to .streamlit/secrets.toml (never commit this file):  OPENAI_API_KEY = "..."   (optional: OPENAI_MODEL = "...")
streamlit run app.py
python -m pytest tests          # 31 tests, with a fake AI client, no key needed
```
The theme file must be at `.streamlit/config.toml` (inside the `.streamlit` folder) so the app stays in its light theme. On Streamlit Cloud, put `OPENAI_API_KEY` under the app's Secrets. Each app has its own secrets.

## Files
| File | What is in it |
|---|---|
| `app.py` | The Streamlit screens and styling |
| `agent.py` | Text cleaning, the OpenAI wrapper, keyword search, the admission model, the red-flag rules, and the nine-step agent |
| `brief.py` | The home checklist, the story-group comparison, and the review brief (one card per section) |
| `assets/favicon.png` | The Handrail "H" icon for the browser tab |
| `build_ml.py` | Rebuilds the story groups and the admission evaluation from the NEISS file |
| `data/` | The notes with their story groups, and the model metrics |
| `benchmark/` | The 37 cases, the script, and the results from the main repository |
| `docs/agent_workflow.png` | The workflow figure on the How it works screen |
| `tests/` | Tests for the agent and the brief |

## Limits
- The checklist is general fall-prevention guidance, not medical advice and not a home assessment. A different handout from an emergency room may list other items.
- The recency check and the "Get help now" and "keep an eye on them" wording paraphrase public CDC and National Institute on Aging guidance. I wrote the short lists myself, and they are not a clinical screen.
- The red-flag word list is English only, and I wrote it myself. The 20-phrase check is small and I wrote the phrases, so it shows the rules handle common hurried wording, not that they catch every case.
- The benchmark tests the agent pipeline: the search, the tags, the summaries, and the safety checks. It does not test the screens a person moves through. I check those with a manual test sheet, and I have not run a usability test of the new flow with people yet.
- I could only test the new screens with stand-ins and then by hand in the deployed app, so they may look different on other Streamlit versions.

Claude helped me write this code. I read it, ran the tests, and went through each screen myself.
