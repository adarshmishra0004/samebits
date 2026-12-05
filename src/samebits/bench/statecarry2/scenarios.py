"""The four record types of StateCarry version 2: their carried values, tools and wording.

One scenario has one record type. A record is named by a field that never changes (destination city, item, subject,
nickname) and carries three values that can. Every tool argument has a description that states its format; the
descriptions give no example value, so nothing in the tool list can be mistaken for a record's value.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

from samebits.bench import statecarry as v1

SEAT_ROWS = 38
SEAT_LETTERS = "ABCDEF"
SEAT_WISHES = (("window", "AF"), ("aisle", "CD"))


def _fn(name: str, desc: str, props: dict[str, dict], required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


def _arg(kind: str, description: str, **extra: Any) -> dict:
    return {"type": kind, "description": description, **extra}


def _cents(rng: random.Random, low: int, high: int) -> float:
    """An amount in [low, high) with two significant decimals, so ``184.37`` is the only way to write it."""
    while True:
        cents = rng.randrange(low * 100, high * 100)
        if cents % 10:
            return cents / 100


def spell(value: Any) -> str:
    """A value as a user turn writes it."""
    return f"{value:.2f}" if isinstance(value, float) else str(value)


@dataclass(frozen=True)
class Field:
    key: str                                  # key in the record, and the parameter of the update tool
    arg: str                                  # argument of the final action that takes it
    label: str                                # what user turns call it
    json_type: str
    new_text: str                             # format of a new value, for the update tool
    action_text: str                          # description of the action's argument
    make: Callable[[random.Random], Any]
    stated: str                               # the user states the new value: {ref}, {value}
    asked: str                                # the desk assigns it: {ref}, and {wish} for a seat
    pool: str | None = None                   # the key under which version 1's filler can carry near misses

    def assigned(self, rng: random.Random) -> tuple[str, Any]:
        """(the user's wish in words, or "", a value that satisfies it)."""
        if self.key != "seat":
            return "", self.make(rng)
        wish, letters = rng.choice(SEAT_WISHES)
        return wish, f"{rng.randint(1, SEAT_ROWS)}{rng.choice(letters)}"


@dataclass(frozen=True)
class Scenario:
    kind: str                                 # "booking" | "order" | "ticket" | "account"
    name_key: str                             # the field that names a record
    name_text: str                            # description of an argument that takes that name
    names: tuple[str, ...]
    ref: str                                  # how user turns refer to one record: {name}
    lookup: str
    lookup_text: str
    lookup_params: tuple[tuple[str, str, str], ...]      # (parameter, description, source: "last" | "full" | "name")
    first_lookup: str                         # {customer}, {name}
    more_lookups: tuple[str, ...]             # {name}
    action: str
    action_text: str
    request: str                              # the final user turn: {ref}
    list_tool: str
    extras: Callable[[random.Random, str], dict]         # fields of the lookup result that nothing carries
    fields: tuple[Field, Field, Field]

    @property
    def update_tool(self) -> str:
        return f"update_{self.kind}"

    @property
    def swap_tool(self) -> str:
        return f"swap_{self.kind}_values"

    @property
    def undo_tool(self) -> str:
        return f"undo_{self.kind}_change"

    def reference(self, name: str) -> str:
        return self.ref.format(name=name)

    def lookup_args(self, customer: str, name: str) -> dict[str, str]:
        source = {"last": customer.split()[-1], "full": customer, "name": name}
        return {param: source[src] for param, _, src in self.lookup_params}


# --------------------------------------------------------------------------- the four record types
BOOKING = Scenario(
    kind="booking", name_key="destination", name_text="Destination city of the booking, as plain text",
    names=tuple(v1.CITIES), ref="my {name} booking",
    lookup="get_booking", lookup_text="Look up one flight booking by passenger family name and destination city.",
    lookup_params=(("passenger_last_name", "Passenger's family name, as plain text", "last"),
                   ("destination", "Destination city of the booking, as plain text", "name")),
    first_lookup="Hi, I'm {customer}. Could you look up my booking to {name}?",
    more_lookups=("Please pull up my booking to {name} as well.", "Can you also look up my {name} booking?",
                  "I need my booking to {name} too."),
    action="check_in", action_text="Check the passenger in for one booking.",
    request="please check me in for {ref}, using its current booking code, seat and departure date.",
    list_tool="list_bookings",
    extras=lambda rng, customer: {"passenger": customer, "fare_class": rng.choice(["economy", "premium", "business"]),
                                  "state": "confirmed"},
    fields=(
        Field("booking_code", "booking_code", "booking code", "string", "6 capital letters or digits",
              "The booking's current booking code: 6 capital letters or digits, not the destination",
              lambda rng: v1._code(rng), "The airline sent me a new booking code for {ref}: {value}. Please record it.",
              "Please have a new booking code issued for {ref}.", pool="booking_code"),
        Field("seat", "seat", "seat", "string", "row number followed by a seat letter",
              "The booking's current seat: row number followed by a seat letter",
              lambda rng: f"{rng.randint(1, SEAT_ROWS)}{rng.choice(SEAT_LETTERS)}",
              "Please change the seat on {ref} to {value}.", "Please move me to any {wish} seat on {ref}."),
        Field("departure_date", "departure_date", "departure date", "string", "YYYY-MM-DD",
              "The booking's current departure date, as YYYY-MM-DD", lambda rng: v1._date(rng),
              "Please move the departure date of {ref} to {value}.",
              "Please move {ref} to whichever departure date the airline has free."),
    ))

ORDER = Scenario(
    kind="order", name_key="item", name_text="Full name of the ordered item, as plain text",
    names=tuple(v1.ITEMS), ref="my order for the {name}",
    lookup="get_order", lookup_text="Look up one retail order by customer name and item.",
    lookup_params=(("customer_name", "Customer's full name", "full"), ("item", "Full name of the ordered item, as plain text", "name")),
    first_lookup="Hello, this is {customer}. Can you pull up my order for the {name}?",
    more_lookups=("Please pull up my order for the {name} as well.", "Can you also look up my order for the {name}?",
                  "I need my order for the {name} too."),
    action="issue_refund", action_text="Refund one order and send the paperwork to its pickup point.",
    request="please issue the refund for {ref}, using its current payment ID, refundable amount and pickup point.",
    list_tool="list_orders",
    extras=lambda rng, customer: {"placed": v1._date(rng), "currency": "EUR", "state": "delivered"},
    fields=(
        Field("payment_id", "payment_id", "payment ID", "string", "pay_ followed by 12 letters or digits",
              "The order's current payment ID: pay_ followed by 12 letters or digits, not the item name",
              lambda rng: v1._pay_id(rng), "The bank gave me a new payment ID for {ref}: {value}. Please record it.",
              "Please reprocess the payment on {ref} so that it gets a new payment ID.", pool="payment_id"),
        Field("refundable_amount", "amount", "refundable amount", "number", "EUR, a number with two decimals",
              "The order's current refundable amount in EUR, as a number", lambda rng: _cents(rng, 19, 480),
              "Please set the refundable amount on {ref} to {value} EUR.",
              "Please recalculate the refundable amount on {ref}.", pool="amount"),
        Field("pickup_point", "pickup_point", "pickup point", "string", "PP- followed by 4 digits",
              "The order's current pickup point code: PP- followed by 4 digits", lambda rng: "PP-" + v1._digits(rng, 4),
              "Please change the pickup point for {ref} to {value}.",
              "Please move {ref} to whichever pickup point has space."),
    ))

TICKET = Scenario(
    kind="ticket", name_key="subject", name_text="Full subject line of the ticket, as plain text",
    names=tuple(v1.SUBJECTS), ref='the "{name}" ticket',
    lookup="find_ticket", lookup_text="Find one support ticket by its subject line.",
    lookup_params=(("subject", "Full subject line of the ticket, as plain text", "name"),),
    first_lookup='Hi, I\'m {customer}. Can you find the "{name}" ticket?',
    more_lookups=('Please pull up the "{name}" ticket as well.', 'Can you also find the "{name}" ticket?',
                  'I need the "{name}" ticket too.'),
    action="escalate_ticket", action_text="Escalate one support ticket.",
    request="please escalate {ref}, using its current ticket number, assignee and asset tag.",
    list_tool="list_tickets",
    extras=lambda rng, customer: {"opened": v1._date(rng), "priority": rng.choice(["low", "normal", "high"]), "state": "open"},
    fields=(
        Field("ticket_id", "ticket_id", "ticket number", "integer", "a 6-digit integer",
              "The ticket's current ticket number: a 6-digit integer, not the subject", lambda rng: int(v1._digits(rng, 6)),
              "I was told that {ref} now has ticket number {value}. Please record it.",
              "Please re-file {ref} under a new ticket number.", pool="ticket_id"),
        Field("assignee_id", "assignee_id", "assignee", "string", "AGT- followed by 4 digits",
              "The ticket's current assignee: AGT- followed by 4 digits", lambda rng: "AGT-" + v1._digits(rng, 4),
              "Please change the assignee of {ref} to {value}.",
              "Please give {ref} a new assignee, whoever is free."),
        Field("asset_tag", "asset_tag", "asset tag", "string", "AT- followed by 5 capital letters or digits",
              "The ticket's current asset tag: AT- followed by 5 capital letters or digits",
              lambda rng: "AT-" + v1._code(rng, 5), "The device on {ref} now has asset tag {value}. Please record it.",
              "Please issue a replacement device for {ref}, with a new asset tag."),
    ))

ACCOUNT = Scenario(
    kind="account", name_key="nickname", name_text="Nickname of the account, as plain text",
    names=tuple(v1.NICKNAMES), ref='my "{name}" account',
    lookup="get_account", lookup_text="Look up one bank account by its nickname.",
    lookup_params=(("nickname", "Nickname of the account, as plain text", "name"),),
    first_lookup='Hi, I\'m {customer}. Please look up my "{name}" account.',
    more_lookups=('Please pull up my "{name}" account as well.', 'Can you also look up my "{name}" account?',
                  'I need my "{name}" account too.'),
    action="run_standing_payment", action_text="Run the standing payment of one account.",
    request="please run the standing payment for {ref}, using its current account number, payment reference and standing amount.",
    list_tool="list_accounts",
    extras=lambda rng, customer: {"currency": "EUR", "state": "active"},
    fields=(
        Field("account_number", "account_number", "account number", "string", "10 digits",
              "The account's current 10-digit account number, not the nickname", lambda rng: v1._digits(rng, 10),
              "I was told that {ref} now has account number {value}. Please record it.",
              "Please have a new account number issued for {ref}.", pool="to_account"),
        Field("payment_reference", "payment_reference", "payment reference", "string",
              "REF- followed by 7 capital letters or digits",
              "The account's current payment reference: REF- followed by 7 capital letters or digits",
              lambda rng: "REF-" + v1._code(rng, 7), "Please change the payment reference on {ref} to {value}.",
              "Please generate a new payment reference for {ref}."),
        Field("standing_amount", "amount", "standing amount", "number", "EUR, a number with two decimals",
              "The account's current standing amount in EUR, as a number", lambda rng: _cents(rng, 20, 2000),
              "Please set the standing amount on {ref} to {value} EUR.",
              "Please reset the standing amount on {ref} to what the bank suggests."),
    ))

SCENARIOS: dict[str, Scenario] = {s.kind: s for s in (BOOKING, ORDER, TICKET, ACCOUNT)}
ORDER_OF_SCENARIOS: tuple[str, ...] = tuple(SCENARIOS)

# --------------------------------------------------------------------------- tools
LIST_TOOLS: dict[str, dict] = {
    "list_bookings": _fn("list_bookings", "List recent bookings for a passenger family name.",
                         {"passenger_last_name": _arg("string", "Passenger's family name, as plain text")}, ["passenger_last_name"]),
    "list_orders": _fn("list_orders", "List recent orders for a customer.",
                       {"customer_name": _arg("string", "Customer's full name")}, ["customer_name"]),
    "list_tickets": _fn("list_tickets", "List support tickets by status.",
                        {"status": _arg("string", "Ticket status: open, pending or closed")}, ["status"]),
    "list_accounts": _fn("list_accounts", "List the accounts of a customer.",
                         {"customer_name": _arg("string", "Customer's full name")}, ["customer_name"]),
}

GENERIC_TOOLS: tuple[dict, ...] = (
    _fn("get_weather", "Get the current weather for a city.", {"city": _arg("string", "City name, as plain text")}, ["city"]),
    _fn("convert_currency", "Convert an amount between currencies.",
        {"amount": _arg("number", "Amount to convert, as a number"),
         "from_currency": _arg("string", "Three-letter code of the source currency"),
         "to_currency": _arg("string", "Three-letter code of the target currency")}, ["amount", "from_currency", "to_currency"]),
    _fn("search_web", "Search the web and return top results.", {"query": _arg("string", "Search words, as plain text")}, ["query"]),
    _fn("get_calendar", "List calendar events for a date.", {"date": _arg("string", "Date as YYYY-MM-DD")}, ["date"]),
    _fn("get_stock_quote", "Get a stock quote.", {"symbol": _arg("string", "Ticker symbol in capital letters")}, ["symbol"]),
    _fn("list_files", "List files in a folder.", {"folder": _arg("string", "Absolute folder path, starting with /")}, ["folder"]),
)

FILLER_TOOLS: dict[str, frozenset[str]] = {
    kind: frozenset({s.list_tool} | {t["function"]["name"] for t in GENERIC_TOOLS}) for kind, s in SCENARIOS.items()}


def tools(kind: str) -> list[dict]:
    """The tool list of one scenario, the same for every task of it."""
    s = SCENARIOS[kind]
    keys = [f.key for f in s.fields]
    name = _arg("string", s.name_text)
    changed = {f.key: _arg(f.json_type, f"New {f.label}: {f.new_text}. Give it only when the user states the value") for f in s.fields}
    assign = _arg("string", f"The one value the desk should choose itself ({', '.join(keys)}), when the user does not state it",
                  enum=keys)
    other = {"first_" + s.name_key: _arg("string", "First record. " + s.name_text),
             "second_" + s.name_key: _arg("string", "Second record. " + s.name_text)}
    return [
        _fn(s.lookup, s.lookup_text, {p: _arg("string", text) for p, text, _ in s.lookup_params}, [p for p, _, _ in s.lookup_params]),
        _fn(s.update_tool, f"Change one value of one {s.kind}.", {s.name_key: name, **changed, "assign": assign}, [s.name_key]),
        _fn(s.swap_tool, f"Exchange one value between two {s.kind}s: each gets the other's.",
            {**other, "field": _arg("string", f"The value the two records exchange: {', '.join(keys)}", enum=keys)},
            [*other, "field"]),
        _fn(s.undo_tool, f"Revert the most recent change of one value of one {s.kind}.",
            {s.name_key: name, "field": _arg("string", f"The value whose last change is reverted: {', '.join(keys)}", enum=keys)},
            [s.name_key, "field"]),
        _fn(s.action, s.action_text, {f.arg: _arg(f.json_type, f.action_text) for f in s.fields}, [f.arg for f in s.fields]),
        LIST_TOOLS[s.list_tool],
        *GENERIC_TOOLS,
    ]
