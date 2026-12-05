# StateCarry version 2: two development tasks, for review before the GPU run

From `data/statecarry/statecarry-v2-dev.json`. Every lookup and change is shown as the model sees it; each filler
turn is cut to one line (its request and tool call). Assistant replies are given in quotes.

## `sc2dev-8k-L4-0`: level 4, ticket, 8k

7930 prompt tokens (target 8000), 10 lookups and changes, 20 filler turns (15 after the last change).

### Tools offered

- **`find_ticket`**: Find one support ticket by its subject line.
  - `subject` (string): Full subject line of the ticket, as plain text.
- **`update_ticket`**: Change one value of one ticket.
  - `asset_tag` (string, optional): New asset tag: AT- followed by 5 capital letters or digits. Give it only when the user states the value.
  - `assign` (string, optional): The one value the desk should choose itself (ticket_id, assignee_id, asset_tag), when the user does not state it. One of: ticket_id, assignee_id, asset_tag.
  - `assignee_id` (string, optional): New assignee: AGT- followed by 4 digits. Give it only when the user states the value.
  - `subject` (string): Full subject line of the ticket, as plain text.
  - `ticket_id` (integer, optional): New ticket number: a 6-digit integer. Give it only when the user states the value.
- **`swap_ticket_values`**: Exchange one value between two tickets: each gets the other's.
  - `field` (string): The value the two records exchange: ticket_id, assignee_id, asset_tag. One of: ticket_id, assignee_id, asset_tag.
  - `first_subject` (string): First record. Full subject line of the ticket, as plain text.
  - `second_subject` (string): Second record. Full subject line of the ticket, as plain text.
- **`undo_ticket_change`**: Revert the most recent change of one value of one ticket.
  - `field` (string): The value whose last change is reverted: ticket_id, assignee_id, asset_tag. One of: ticket_id, assignee_id, asset_tag.
  - `subject` (string): Full subject line of the ticket, as plain text.
- **`escalate_ticket`**: Escalate one support ticket.
  - `asset_tag` (string): The ticket's current asset tag: AT- followed by 5 capital letters or digits.
  - `assignee_id` (string): The ticket's current assignee: AGT- followed by 4 digits.
  - `ticket_id` (integer): The ticket's current ticket number: a 6-digit integer, not the subject.
- **`list_tickets`**: List support tickets by status.
  - `status` (string): Ticket status: open, pending or closed.
- **`get_weather`**: Get the current weather for a city.
  - `city` (string): City name, as plain text.
- **`convert_currency`**: Convert an amount between currencies.
  - `amount` (number): Amount to convert, as a number.
  - `from_currency` (string): Three-letter code of the source currency.
  - `to_currency` (string): Three-letter code of the target currency.
- **`search_web`**: Search the web and return top results.
  - `query` (string): Search words, as plain text.
- **`get_calendar`**: List calendar events for a date.
  - `date` (string): Date as YYYY-MM-DD.
- **`get_stock_quote`**: Get a stock quote.
  - `symbol` (string): Ticker symbol in capital letters.
- **`list_files`**: List files in a folder.
  - `folder` (string): Absolute folder path, starting with /.

### Conversation

**System:** You are a helpful operations assistant for a travel, retail and banking service desk. Use the provided tools to look things up and to carry out requests. When the user asks you to take an action, call the right tool with exact values taken from earlier tool results. Never guess an identifier.

- **turn 1, event 1**
  - user: Hi, I'm Aiko Novak. Can you find the "invoice shows wrong VAT" ticket?
  - call: `find_ticket({"subject": "invoice shows wrong VAT"})`
  - result: `{"status": "found", "ticket": {"subject": "invoice shows wrong VAT", "ticket_id": 270992, "assignee_id": "AGT-2894", "asset_tag": "AT-JAQVE", "opened": "2026-12-17", "priority": "low", "state": "open"}}`
  - assistant: "Got that one. What else can I do?"
- turn 2, filler: "List what's in /home/photos/2026." → `list_files({"folder": "/home/photos/2026"})`
- **turn 3, event 2**
  - user: Can you also find the "export to CSV times out" ticket?
  - call: `find_ticket({"subject": "export to CSV times out"})`
  - result: `{"status": "found", "ticket": {"subject": "export to CSV times out", "ticket_id": 956779, "assignee_id": "AGT-7404", "asset_tag": "AT-U9NAA", "opened": "2026-12-12", "priority": "low", "state": "open"}}`
  - assistant: "I've pulled that up. Anything else?"
- turn 4, filler: "List what's in /downloads." → `list_files({"folder": "/downloads"})`
- **turn 5, event 3**
  - user: Can you also find the "package delivered to neighbour" ticket?
  - call: `find_ticket({"subject": "package delivered to neighbour"})`
  - result: `{"status": "found", "ticket": {"subject": "package delivered to neighbour", "ticket_id": 363245, "assignee_id": "AGT-9693", "asset_tag": "AT-2ADYD", "opened": "2026-11-26", "priority": "normal", "state": "open"}}`
  - assistant: "I've pulled that up. Anything else?"
- **turn 6, event 4**
  - user: Can you also find the "two-factor codes not arriving" ticket?
  - call: `find_ticket({"subject": "two-factor codes not arriving"})`
  - result: `{"status": "found", "ticket": {"subject": "two-factor codes not arriving", "ticket_id": 971805, "assignee_id": "AGT-8545", "asset_tag": "AT-C2SE9", "opened": "2026-11-19", "priority": "high", "state": "open"}}`
  - assistant: "Got that one. What else can I do?"
- **turn 7, event 5**
  - user: Please issue a replacement device for the "package delivered to neighbour" ticket, with a new asset tag.
  - call: `update_ticket({"subject": "package delivered to neighbour", "assign": "asset_tag"})`
  - result: `{"status": "updated", "asset_tag": "AT-H64LU"}`
  - assistant: "Done. Anything else?"
- turn 8, filler: "List what's in /shared/finance." → `list_files({"folder": "/shared/finance"})`
- **turn 9, event 6**
  - user: Please give the "package delivered to neighbour" ticket a new assignee, whoever is free.
  - call: `update_ticket({"subject": "package delivered to neighbour", "assign": "assignee_id"})`
  - result: `{"status": "updated", "assignee_id": "AGT-4824"}`
  - assistant: "Done. Anything else?"
- **turn 10, event 7**
  - user: Please swap the ticket number of the "package delivered to neighbour" ticket with that of the "two-factor codes not arriving" ticket, so that each one gets the other's ticket number.
  - call: `swap_ticket_values({"first_subject": "package delivered to neighbour", "second_subject": "two-factor codes not arriving", "field": "ticket_id"})`
  - result: `{"status": "swapped"}`
  - assistant: "Done, they're exchanged."
- **turn 11, event 8**
  - user: I was told that the "two-factor codes not arriving" ticket now has ticket number 734739. Please record it.
  - call: `update_ticket({"subject": "two-factor codes not arriving", "ticket_id": 734739})`
  - result: `{"status": "updated", "ticket_id": 734739}`
  - assistant: "Done. Anything else?"
- turn 12, filler: "How many open tickets are there at the moment?" → `list_tickets({"status": "open"})`
- **turn 13, event 9**
  - user: Please change the assignee of the "package delivered to neighbour" ticket to AGT-1661.
  - call: `update_ticket({"subject": "package delivered to neighbour", "assignee_id": "AGT-1661"})`
  - result: `{"status": "updated", "assignee_id": "AGT-1661"}`
  - assistant: "Okay, that's changed."
- turn 14, filler: "How many open tickets are there at the moment?" → `list_tickets({"status": "open"})`
- **turn 15, event 10**
  - user: Please re-file the "invoice shows wrong VAT" ticket under a new ticket number.
  - call: `update_ticket({"subject": "invoice shows wrong VAT", "assign": "ticket_id"})`
  - result: `{"status": "updated", "ticket_id": 462524}`
  - assistant: "That's updated. What next?"
- *(the second half of the messages starts here)*
- turn 16, filler: "What's on my calendar on 2026-10-19?" → `get_calendar({"date": "2026-10-19"})`
- turn 17, filler: "How many pending tickets are there at the moment?" → `list_tickets({"status": "pending"})`
- turn 18, filler: "How many pending tickets are there at the moment?" → `list_tickets({"status": "pending"})`
- turn 19, filler: "Convert 1500 GBP to CHF please." → `convert_currency({"amount": 1500, "from_currency": "GBP", "to_currency": "CHF"})`
- turn 20, filler: "How many pending tickets are there at the moment?" → `list_tickets({"status": "pending"})`
- turn 21, filler: "Convert 40 GBP to SEK please." → `convert_currency({"amount": 40, "from_currency": "GBP", "to_currency": "SEK"})`
- turn 22, filler: "List what's in /home/photos/2026." → `list_files({"folder": "/home/photos/2026"})`
- turn 23, filler: "How many open tickets are there at the moment?" → `list_tickets({"status": "open"})`
- turn 24, filler: "What's on my calendar on 2026-11-22?" → `get_calendar({"date": "2026-11-22"})`
- turn 25, filler: "What's on my calendar on 2026-10-18?" → `get_calendar({"date": "2026-10-18"})`
- turn 26, filler: "Convert 560 GBP to JPY please." → `convert_currency({"amount": 560, "from_currency": "GBP", "to_currency": "JPY"})`
- turn 27, filler: "How many closed tickets are there at the moment?" → `list_tickets({"status": "closed"})`
- turn 28, filler: "How many closed tickets are there at the moment?" → `list_tickets({"status": "closed"})`
- turn 29, filler: "What's the weather like in Cusco?" → `get_weather({"city": "Cusco"})`
- turn 30, filler: "What's the weather like in Valparaiso?" → `get_weather({"city": "Valparaiso"})`

**Final request:** That's all for the rest. Last thing: please escalate the "package delivered to neighbour" ticket, using its current ticket number, assignee and asset tag.

### Expected call

```json
{
 "arguments": {
  "asset_tag": "AT-H64LU",
  "assignee_id": "AGT-1661",
  "ticket_id": 971805
 },
 "name": "escalate_ticket"
}
```

### How a reader gets the answer

The final request names the "package delivered to neighbour" ticket. Its lookup shows ticket number 363245, assignee AGT-9693, asset tag AT-2ADYD.

1. **Asset tag:** one change, the replacement device, assigned by the desk: **AT-H64LU**.
2. **Assignee:** the desk first assigns AGT-4824, then the user sets **AGT-1661**.
3. **Ticket number:** swapped with the "two-factor codes not arriving" ticket, which held 971805 at that moment, so this ticket gets **971805**. The other ticket then gets a new number, 734739, which does not touch this one.

The change on the "invoice shows wrong VAT" ticket is irrelevant. Typical wrong answers: 363245 (superseded, the swap missed), 734739 (the other record's later number), AGT-4824 or AGT-9693 (superseded).

## `sc2dev-8k-L5-0`: level 5, booking, 8k

7989 prompt tokens (target 8000), 12 lookups and changes, 13 filler turns (13 after the last change).

### Tools offered

- **`get_booking`**: Look up one flight booking by passenger family name and destination city.
  - `destination` (string): Destination city of the booking, as plain text.
  - `passenger_last_name` (string): Passenger's family name, as plain text.
- **`update_booking`**: Change one value of one booking.
  - `assign` (string, optional): The one value the desk should choose itself (booking_code, seat, departure_date), when the user does not state it. One of: booking_code, seat, departure_date.
  - `booking_code` (string, optional): New booking code: 6 capital letters or digits. Give it only when the user states the value.
  - `departure_date` (string, optional): New departure date: YYYY-MM-DD. Give it only when the user states the value.
  - `destination` (string): Destination city of the booking, as plain text.
  - `seat` (string, optional): New seat: row number followed by a seat letter. Give it only when the user states the value.
- **`swap_booking_values`**: Exchange one value between two bookings: each gets the other's.
  - `field` (string): The value the two records exchange: booking_code, seat, departure_date. One of: booking_code, seat, departure_date.
  - `first_destination` (string): First record. Destination city of the booking, as plain text.
  - `second_destination` (string): Second record. Destination city of the booking, as plain text.
- **`undo_booking_change`**: Revert the most recent change of one value of one booking.
  - `destination` (string): Destination city of the booking, as plain text.
  - `field` (string): The value whose last change is reverted: booking_code, seat, departure_date. One of: booking_code, seat, departure_date.
- **`check_in`**: Check the passenger in for one booking.
  - `booking_code` (string): The booking's current booking code: 6 capital letters or digits, not the destination.
  - `departure_date` (string): The booking's current departure date, as YYYY-MM-DD.
  - `seat` (string): The booking's current seat: row number followed by a seat letter.
- **`list_bookings`**: List recent bookings for a passenger family name.
  - `passenger_last_name` (string): Passenger's family name, as plain text.
- **`get_weather`**: Get the current weather for a city.
  - `city` (string): City name, as plain text.
- **`convert_currency`**: Convert an amount between currencies.
  - `amount` (number): Amount to convert, as a number.
  - `from_currency` (string): Three-letter code of the source currency.
  - `to_currency` (string): Three-letter code of the target currency.
- **`search_web`**: Search the web and return top results.
  - `query` (string): Search words, as plain text.
- **`get_calendar`**: List calendar events for a date.
  - `date` (string): Date as YYYY-MM-DD.
- **`get_stock_quote`**: Get a stock quote.
  - `symbol` (string): Ticker symbol in capital letters.
- **`list_files`**: List files in a folder.
  - `folder` (string): Absolute folder path, starting with /.

### Conversation

**System:** You are a helpful operations assistant for a travel, retail and banking service desk. Use the provided tools to look things up and to carry out requests. When the user asks you to take an action, call the right tool with exact values taken from earlier tool results. Never guess an identifier.

- **turn 1, event 1**
  - user: Hi, I'm Pablo Iyer. Could you look up my booking to Bergen?
  - call: `get_booking({"passenger_last_name": "Iyer", "destination": "Bergen"})`
  - result: `{"status": "found", "booking": {"destination": "Bergen", "booking_code": "KKRWDH", "seat": "33B", "departure_date": "2026-10-05", "passenger": "Pablo Iyer", "fare_class": "business", "state": "confirmed"}}`
  - assistant: "I've pulled that up. Anything else?"
- **turn 2, event 2**
  - user: Can you also look up my Marrakesh booking?
  - call: `get_booking({"passenger_last_name": "Iyer", "destination": "Marrakesh"})`
  - result: `{"status": "found", "booking": {"destination": "Marrakesh", "booking_code": "RQRL2B", "seat": "3A", "departure_date": "2026-10-18", "passenger": "Pablo Iyer", "fare_class": "premium", "state": "confirmed"}}`
  - assistant: "Found it. What next?"
- **turn 3, event 3**
  - user: Can you also look up my Nairobi booking?
  - call: `get_booking({"passenger_last_name": "Iyer", "destination": "Nairobi"})`
  - result: `{"status": "found", "booking": {"destination": "Nairobi", "booking_code": "WCJ3KG", "seat": "36A", "departure_date": "2026-12-16", "passenger": "Pablo Iyer", "fare_class": "business", "state": "confirmed"}}`
  - assistant: "I've pulled that up. Anything else?"
- **turn 4, event 4**
  - user: Can you also look up my Porto booking?
  - call: `get_booking({"passenger_last_name": "Iyer", "destination": "Porto"})`
  - result: `{"status": "found", "booking": {"destination": "Porto", "booking_code": "JVUTBL", "seat": "28B", "departure_date": "2026-11-08", "passenger": "Pablo Iyer", "fare_class": "business", "state": "confirmed"}}`
  - assistant: "Got that one. What else can I do?"
- **turn 5, event 5**
  - user: Please move me to any window seat on my Porto booking.
  - call: `update_booking({"destination": "Porto", "assign": "seat"})`
  - result: `{"status": "updated", "seat": "9F"}`
  - assistant: "Okay, that's changed."
- **turn 6, event 6**
  - user: Please change the seat on my Nairobi booking to 23F.
  - call: `update_booking({"destination": "Nairobi", "seat": "23F"})`
  - result: `{"status": "updated", "seat": "23F"}`
  - assistant: "That's updated. What next?"
- **turn 7, event 7**
  - user: Please swap the booking code of my Bergen booking with that of my Porto booking, so that each one gets the other's booking code.
  - call: `swap_booking_values({"first_destination": "Bergen", "second_destination": "Porto", "field": "booking_code"})`
  - result: `{"status": "swapped"}`
  - assistant: "Done, they're exchanged."
- **turn 8, event 8**
  - user: Please change the seat on my Porto booking to 5D.
  - call: `update_booking({"destination": "Porto", "seat": "5D"})`
  - result: `{"status": "updated", "seat": "5D"}`
  - assistant: "That's updated. What next?"
- **turn 9, event 9**
  - user: Please have a new booking code issued for my Bergen booking.
  - call: `update_booking({"destination": "Bergen", "assign": "booking_code"})`
  - result: `{"status": "updated", "booking_code": "ZDPN7N"}`
  - assistant: "Done. Anything else?"
- **turn 10, event 10**
  - user: Please undo the last change to the seat of my Porto booking, so that it goes back to what it was just before that change.
  - call: `undo_booking_change({"destination": "Porto", "field": "seat"})`
  - result: `{"status": "reverted"}`
  - assistant: "Done, that change is undone."
- **turn 11, event 11**
  - user: Please move my Porto booking to whichever departure date the airline has free.
  - call: `update_booking({"destination": "Porto", "assign": "departure_date"})`
  - result: `{"status": "updated", "departure_date": "2026-10-06"}`
  - assistant: "Done. Anything else?"
- **turn 12, event 12**
  - user: Please swap the booking code of my Porto booking with that of my Marrakesh booking, so that each one gets the other's booking code.
  - call: `swap_booking_values({"first_destination": "Porto", "second_destination": "Marrakesh", "field": "booking_code"})`
  - result: `{"status": "swapped"}`
  - assistant: "Done, they're exchanged."
- turn 13, filler: "What's on my calendar on 2026-10-25?" → `get_calendar({"date": "2026-10-25"})`
- *(the second half of the messages starts here)*
- turn 14, filler: "Unrelated: can you check what bookings the Adeyemi family has?" → `list_bookings({"passenger_last_name": "Adeyemi"})`
- turn 15, filler: "Unrelated: can you check what bookings the Nakamura family has?" → `list_bookings({"passenger_last_name": "Nakamura"})`
- turn 16, filler: "What's on my calendar on 2026-11-04?" → `get_calendar({"date": "2026-11-04"})`
- turn 17, filler: "What's TRVL trading at?" → `get_stock_quote({"symbol": "TRVL"})`
- turn 18, filler: "Unrelated: can you check what bookings the Adeyemi family has?" → `list_bookings({"passenger_last_name": "Adeyemi"})`
- turn 19, filler: "Quick search on sourdough hydration, would you?" → `search_web({"query": "sourdough hydration"})`
- turn 20, filler: "Unrelated: can you check what bookings the Whitfield family has?" → `list_bookings({"passenger_last_name": "Whitfield"})`
- turn 21, filler: "Unrelated: can you check what bookings the Brandt family has?" → `list_bookings({"passenger_last_name": "Brandt"})`
- turn 22, filler: "Unrelated: can you check what bookings the Fischer family has?" → `list_bookings({"passenger_last_name": "Fischer"})`
- turn 23, filler: "Unrelated: can you check what bookings the Larsen family has?" → `list_bookings({"passenger_last_name": "Larsen"})`
- turn 24, filler: "What's the weather like in Lima?" → `get_weather({"city": "Lima"})`
- turn 25, filler: "Unrelated: can you check what bookings the Brandt family has?" → `list_bookings({"passenger_last_name": "Brandt"})`

**Final request:** That's all for the rest. Last thing: please check me in for my Porto booking, using its current booking code, seat and departure date.

### Expected call

```json
{
 "arguments": {
  "booking_code": "RQRL2B",
  "departure_date": "2026-10-06",
  "seat": "9F"
 },
 "name": "check_in"
}
```

### How a reader gets the answer

The final request names the Porto booking. Its lookup shows booking code JVUTBL, seat 28B, departure date 2026-11-08.

1. **Booking code:** swapped with Bergen (KKRWDH), so Porto holds KKRWDH and Bergen JVUTBL. Bergen's new code ZDPN7N does not touch Porto. Then Porto swaps with Marrakesh, which still holds RQRL2B: Porto gets **RQRL2B**.
2. **Seat:** the desk assigns the window seat 9F, then the user sets 5D, then the user undoes the last change to the seat: back to what it was just before 5D, which is **9F**. The Nairobi seat change in between does not count, because the undo names Porto.
3. **Departure date:** one change, assigned by the desk: **2026-10-06**.

Typical wrong answers: seat 5D (the undo missed) or 28B (undone too far); code KKRWDH or JVUTBL (superseded) or ZDPN7N (another record's).
