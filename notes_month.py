#!/usr/bin/env python
"""notes_month.py -- a month of realistic work-and-life notes (4 weeks, 20 weekdays) for the HopMem note taker.

    python notes_month.py --write month.md        # write the notes as Markdown for `hopmem_notes.py add --file month.md --lines`
    python notes_month.py --check                 # validate the data (no torch needed)

Every note belongs to a hand-labelled FAMILY (one underlying fact or thread): repeated reminders,
status updates that change over time ("due Friday" -> "due tomorrow" -> "due today"), loose
paraphrases, and one-off facts. QUESTIONS are natural-language questions, each with the family that
answers it; OFFTOPIC and NEARMISS questions have no answer in the notes and must be refused.
Dates are real weekdays (2026-11-09 is a Monday; 2026-12-04 is a Friday).
"""
import argparse
import datetime
import re

# (date, family, note)
NOTES = [
    # ---- week 1
    ("2026-11-09", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-09", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-09", "api", "The API rate limit is 1000 requests per minute."),
    ("2026-11-09", "vendor", "Follow up with the vendor about the SSO contract."),
    ("2026-11-09", "lease", "Lease renewal paperwork arrives this week; sign by December 4."),
    ("2026-11-09", "dentist", "Dentist appointment on November 24 at 8:30am."),
    ("2026-11-09", "rent", "Rent is due on the first of the month."),
    ("2026-11-09", "gym", "Gym on Tuesday and Thursday at 7am."),
    ("2026-11-09", "report", "Weekly status report is due Friday at noon."),
    ("2026-11-10", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-10", "runbook", "Alice will own the migration runbook."),
    ("2026-11-10", "dashboard", "Idea: add a dark mode to the dashboard."),
    ("2026-11-10", "roadmap", "Reviewed the Q4 roadmap with the team."),
    ("2026-11-10", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-10", "api", "The API rate limit is 1000 req/min."),
    ("2026-11-10", "gym", "Gym on Tuesday and Thursday at 7am."),
    ("2026-11-11", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-11", "analytics", "Decision: use Postgres for the analytics store."),
    ("2026-11-11", "staging", "The staging deploy is blocked on the security review."),
    ("2026-11-11", "conference", "Need to book the conference room for Thursday."),
    ("2026-11-11", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-11", "budget", "Budget review moved to next Tuesday afternoon."),
    ("2026-11-12", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-12", "conference", "Conference room booked for 2pm."),
    ("2026-11-12", "car", "Car service appointment Saturday at 10am."),
    ("2026-11-12", "flight", "Flight to Boston on December 11, departs 7:05am."),
    ("2026-11-12", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-12", "gym", "Gym on Tuesday and Thursday at 7am."),
    ("2026-11-12", "roadmap", "Reviewed the Q4 roadmap with the team."),
    ("2026-11-13", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-13", "report", "Weekly status report is due Friday at noon."),
    ("2026-11-13", "wifi", "Guest Wi-Fi password is on the fridge."),
    ("2026-11-13", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-13", "car", "Car needs new brake pads and the quote is 380 dollars."),
    ("2026-11-13", "api", "The API rate limit is 1000 requests per minute."),
    ("2026-11-13", "vendor", "Follow up with the vendor about the SSO contract."),
    # ---- week 2
    ("2026-11-16", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-16", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-16", "flight", "Hotel in Boston booked near the conference venue."),
    ("2026-11-16", "vendor", "Follow up with the vendor about the SSO contract."),
    ("2026-11-16", "flu", "Flu shot at the pharmacy any weekday after 5pm."),
    ("2026-11-16", "budget", "Budget review is Tuesday at 2pm in room 4B."),
    ("2026-11-16", "lease", "The lease renewal is due Friday, December 4; call the landlord."),
    ("2026-11-17", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-17", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-17", "acme", "Customer escalation from Acme about the outage."),
    ("2026-11-17", "hiring", "Interview with Priya for the backend role is Thursday at 11am."),
    ("2026-11-17", "budget", "Budget review: cut the contractor line by 10 percent."),
    ("2026-11-17", "runbook", "Migration runbook needs a rollback section."),
    ("2026-11-17", "gym", "Gym on Tuesday and Thursday at 7am."),
    ("2026-11-17", "roadmap", "Q4 roadmap needs a decision on the search feature."),
    ("2026-11-18", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-18", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-18", "acme", "Acme asked for a root cause by Friday."),
    ("2026-11-18", "staging", "The staging deploy is blocked on the security review."),
    ("2026-11-18", "mom", "Mom's birthday is December 8; order the flowers."),
    ("2026-11-18", "passport", "Passport expires in March; start the renewal in January."),
    ("2026-11-18", "api", "The API rate limit is 1000 requests per minute."),
    ("2026-11-19", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-19", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-19", "runbook", "Alice finished the first draft of the migration runbook."),
    ("2026-11-19", "hiring", "Priya's interview feedback: strong on systems, weaker on testing."),
    ("2026-11-19", "dana", "Dana prefers oat milk in her coffee."),
    ("2026-11-19", "printer", "The printer on the third floor is out of toner."),
    ("2026-11-19", "gym", "Gym on Tuesday and Thursday at 7am."),
    ("2026-11-20", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-20", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-20", "acme", "Customer escalation from Acme resolved."),
    ("2026-11-20", "acme", "Post-mortem for the Acme outage is next week."),
    ("2026-11-20", "report", "Weekly status report is due Friday at noon."),
    ("2026-11-20", "printer", "Toner replaced; the printer works again."),
    ("2026-11-20", "taxes", "Quarterly estimated tax payment is due January 15."),
    ("2026-11-20", "roadmap", "Reviewed the Q4 roadmap with the team."),
    # ---- week 3
    ("2026-11-23", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-23", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-23", "dentist", "Dentist appointment tomorrow at 8:30am."),
    ("2026-11-23", "hiring", "Send Priya the offer today."),
    ("2026-11-23", "vendor", "Vendor sent the updated SSO contract."),
    ("2026-11-23", "newsletter", "Draft the team newsletter by next Friday."),
    ("2026-11-24", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-24", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-24", "dentist", "Next dentist visit in six months."),
    ("2026-11-24", "vendor", "Legal flagged one clause in the vendor SSO contract."),
    ("2026-11-24", "dashboard", "Dark mode for the dashboard needs design sign-off."),
    ("2026-11-24", "gym", "Gym on Tuesday and Thursday at 7am."),
    ("2026-11-24", "roadmap", "Reviewed the Q4 roadmap with the team."),
    ("2026-11-25", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-25", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-25", "staging", "The security review for staging is complete."),
    ("2026-11-25", "analytics", "The Postgres analytics store needs a read replica."),
    ("2026-11-25", "runbook", "Alice's migration runbook passed peer review."),
    ("2026-11-25", "api", "The API rate limit is 1000 req/min."),
    ("2026-11-26", "staging", "The staging deploy went through."),
    ("2026-11-26", "thanksgiving", "Thanksgiving dinner at Dana's place at 3pm."),
    ("2026-11-26", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-27", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-27", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-27", "report", "Weekly status report is due Friday at noon."),
    ("2026-11-27", "car", "Car service done; brake pads replaced."),
    # ---- week 4
    ("2026-11-30", "standup", "Standup is at 9:30am every weekday."),
    ("2026-11-30", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-11-30", "lease", "The lease renewal is due Friday; call the landlord."),
    ("2026-11-30", "acme", "Post-mortem for the Acme outage is on Wednesday at 3pm."),
    ("2026-11-30", "offsite", "Offsite planning meeting on December 10 in the downtown office."),
    ("2026-11-30", "offsite", "Book the conference room for the offsite planning on December 10."),
    ("2026-11-30", "flight", "Check in for the Boston flight 24 hours before."),
    ("2026-11-30", "rent", "Rent is due on the first of the month."),
    ("2026-12-01", "standup", "Standup is at 9:30am every weekday."),
    ("2026-12-01", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-12-01", "hiring", "Priya accepted the offer and starts January 11."),
    ("2026-12-01", "lease", "Call the landlord about the lease renewal on Friday."),
    ("2026-12-01", "roadmap", "Reviewed the Q4 roadmap with the team."),
    ("2026-12-01", "gym", "Gym on Tuesday and Thursday at 7am."),
    ("2026-12-01", "mom", "Flowers for Mom ordered, delivery on December 7."),
    ("2026-12-02", "standup", "Standup is at 9:30am every weekday."),
    ("2026-12-02", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-12-02", "vendor", "Vendor contract signed."),
    ("2026-12-02", "acme", "Acme post-mortem went well; action items assigned."),
    ("2026-12-02", "lease", "The lease renewal is due Friday; call the landlord."),
    ("2026-12-02", "report", "Weekly status report is due Friday at noon."),
    ("2026-12-02", "wifi", "Guest Wi-Fi password is on the fridge."),
    ("2026-12-03", "standup", "Standup is at 9:30am every weekday."),
    ("2026-12-03", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-12-03", "lease", "The lease renewal is due tomorrow; call the landlord."),
    ("2026-12-03", "gym", "Gym on Tuesday and Thursday at 7am."),
    ("2026-12-03", "newsletter", "Team newsletter sent."),
    ("2026-12-03", "runbook", "Alice will ship the migration tomorrow."),
    ("2026-12-04", "standup", "Standup is at 9:30am every weekday."),
    ("2026-12-04", "backup", "The database backup runs at 02:00 UTC."),
    ("2026-12-04", "lease", "The lease renewal is due today; call the landlord."),
    ("2026-12-04", "lease", "Landlord confirmed receipt of the renewal."),
    ("2026-12-04", "runbook", "Alice shipped the migration to production."),
    ("2026-12-04", "report", "Weekly status report is due Friday at noon."),
    ("2026-12-04", "rent", "Rent is due on the first of the month."),
]

# (question, family that answers it)
QUESTIONS = [
    ("when is standup", "standup"),
    ("what time does the team meet every morning", "standup"),
    ("what time does the database backup run", "backup"),
    ("when do the nightly backups happen", "backup"),
    ("what is the API rate limit", "api"),
    ("how many requests per minute can the API handle", "api"),
    ("when do I need to call the landlord", "lease"),
    ("what is the deadline for renewing the lease", "lease"),
    ("who owns the migration runbook", "runbook"),
    ("did the migration ship", "runbook"),
    ("is the staging deploy done", "staging"),
    ("what happened with the Acme outage", "acme"),
    ("when is the Acme post-mortem", "acme"),
    ("where do we stand on the SSO contract", "vendor"),
    ("did the vendor sign the contract", "vendor"),
    ("what did we say about the Q4 roadmap", "roadmap"),
    ("when is the budget review", "budget"),
    ("what is happening to the contractor budget", "budget"),
    ("did I book the conference room", "conference"),
    ("when does Priya start", "hiring"),
    ("how did the backend interview go", "hiring"),
    ("when is my dentist appointment", "dentist"),
    ("when does my flight to Boston leave", "flight"),
    ("where am I staying in Boston", "flight"),
    ("what do I need to do for mom's birthday", "mom"),
    ("when do I go to the gym", "gym"),
    ("when is the weekly report due", "report"),
    ("when is rent due", "rent"),
    ("what is wrong with the car", "car"),
    ("what was the idea for the dashboard", "dashboard"),
    ("which database did we pick for analytics", "analytics"),
    ("what is the guest wifi password", "wifi"),
    ("when does my passport expire", "passport"),
    ("how does Dana take her coffee", "dana"),
    ("when are quarterly taxes due", "taxes"),
    ("when is the team newsletter due", "newsletter"),
    ("when is the offsite planning meeting", "offsite"),
    ("is the printer fixed", "printer"),
    ("where can I get a flu shot", "flu"),
    ("where is thanksgiving dinner", "thanksgiving"),
]

# no answer anywhere in the notes
OFFTOPIC = [
    "what is the capital of France",
    "who won the world cup in 2022",
    "how do I bake sourdough bread",
    "what is the boiling point of water",
    "how tall is Mount Everest",
    "when was the printing press invented",
    "what is the square root of 144",
    "recommend a good science fiction novel",
    "how many moons does Jupiter have",
    "what is the speed of light",
    "who wrote Hamlet",
    "translate hello into Spanish",
    "what is the tallest building in the world",
    "how do vaccines work",
]

# on a topic the notes touch, but the specific answer is not there: should be refused
NEARMISS = [
    "what is the population of Boston",
    "what is the weather in Boston next week",
    "who is the CEO of Acme",
    "what port does Postgres listen on",
    "what is my dentist's phone number",
    "how much is the rent",
]


def write_md(path):
    by_day = {}
    for d, _, t in NOTES:
        by_day.setdefault(d, []).append(t)
    with open(path, "w", encoding="utf-8") as f:
        for d in sorted(by_day):
            wd = datetime.date.fromisoformat(d).strftime("%A")
            f.write(f"# {wd} {d}\n")
            for t in by_day[d]:
                f.write(t + "\n")
            f.write("\n")


def check():
    sent = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")
    dates = [d for d, _, _ in NOTES]
    assert dates == sorted(dates), "notes must be in date order"
    for d in set(dates):
        assert datetime.date.fromisoformat(d).weekday() < 5, f"{d} is a weekend"
    for d, f, t in NOTES:
        assert len(t.split()) >= 3, t
        assert len(sent.split(t)) == 1, f"would be split into several notes: {t}"
        assert "\n" not in t and not t.startswith("#"), t
    fams = {f for _, f, _ in NOTES}
    qf = {f for _, f in QUESTIONS}
    assert qf <= fams, qf - fams
    cnt = {}
    for _, f, _ in NOTES:
        cnt[f] = cnt.get(f, 0) + 1
    print(f"{len(NOTES)} notes over {len(set(dates))} days, {len(fams)} families; "
          f"{len(QUESTIONS)} answerable + {len(OFFTOPIC)} off-topic + {len(NEARMISS)} near-miss questions")
    print("families without a question:", sorted(fams - qf) or "none")
    print("family sizes:", ", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])))
    # near-verbatim repeats are the notes the memory should merge
    from collections import Counter
    rep = Counter(t for _, _, t in NOTES)
    print("verbatim-repeated notes:", sum(1 for v in rep.values() if v > 1), "distinct texts repeated;",
          sum(v - 1 for v in rep.values() if v > 1), "redundant copies")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", help="write the notes as Markdown to this path")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check or not a.write:
        check()
    if a.write:
        write_md(a.write)
        print("wrote", a.write)
