# Service days

Active on date $d$: `calendar` services valid on $d$'s weekday, plus additions, minus removals in `calendar_dates` ([details](../methodology/calendar.md)).

Several feeds: [a day per feed and feed groups](stop-patterns.md#days-and-feed-groups).

Typical day (`representative_date.select_representative_date`):

1. distinct departure times per station and date;
2. day score = median over stations;
3. week score = median of its days of the wanted type;
4. best week, then its best day.

Holidays and exception dates are skipped when possible; long calendars are pre-screened by service count. It is a busy typical day, not an annual average.

**Example.** Cambridge feed: week 1 scores 40, 40, 40, 40, 20 (median 40); week 2 all 36. Week 1 wins; its first 40 is chosen.
