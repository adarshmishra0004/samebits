"""StateCarry version 2 (PREREGISTRATION Decision 19): can the model keep track of a record that CHANGES?

A customer has several similar records, each with three values. The conversation looks every record up, then sets
new values, swaps a value between two records and undoes a change. Filler tool turns sit between and after these
events. The last user turn names one record and asks for an action that needs its three CURRENT values; one model
call, exact match of tool name and typed arguments.

    scenarios.py   record types, tools and wording
    generate.py    tasks, the development set, the study set, the item list
    solver.py      an independent reader: messages only -> the expected call
    scoring.py     exact match, plus the failure type of every wrong argument
    run.py         the adapter: runs version 2 lists, hands version 1 lists to version 1's adapter
    levels.py      Decision 19's level rule on the development run
    __main__.py    CLI: dev / study / verify / items / run / levels

Version 1 (``samebits.bench.statecarry``) is imported, never changed: its filler generator, value makers and dataset
file helpers are reused.
"""
